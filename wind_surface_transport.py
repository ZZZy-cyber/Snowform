"""Downwind surface transport and post-capture stopping distances, SI units."""
import numpy as np
from scipy.signal import lfilter


def surface_transfer(bed, shear, slope, interval, options, time, transverse=None, cross_ledger=None):
    """Relax the rolling flux towards an excess-shear capacity along the fetch.

    Each face can only move existing exposed snow from its upwind cell. The first
    face has zero influx. The last face is a real, separately measured bed outlet.
    """
    original, cover = bed.original, bed.cover
    top = np.argmax(original > 0., axis=0)[None]
    native = np.take_along_axis(original, top, axis=0)[0]
    loose = cover.sum(0)
    native_threshold = bed.thresholds[top[0]]
    variability = options.get("threshold_variability",1.)
    if bed.threshold_factor is not None:
        native_threshold = native_threshold * (1. + variability*(bed.threshold_factor-1.))
    loose_threshold = bed.thresholds[0]
    if bed.deposit_factor is not None:
        loose_threshold = loose_threshold * (1. + variability*(bed.deposit_factor-1.))
    # Blend the thresholds over one surface-grain thickness to avoid toggling
    # the mobility of a whole cell when a trace of redeposit arrives.
    loose_fraction = np.minimum(1., loose/(bed.rho*bed.area*options['active_depth_m']))
    threshold = native_threshold*(1.-loose_fraction) + loose_threshold*loose_fraction
    threshold2 = threshold**2 * np.maximum(.1, 1. + slope/options['rolling_friction'])
    capacity = (options['mobility']*1.2/9.81)*shear*np.maximum(shear**2-threshold2,0.)
    if 'mobile_fraction' in options:
        # A rolling grain occupies surface area. Keep surface discharge below
        # one active grain layer times its mobile fraction and drift velocity.
        maximum = bed.rho*options['active_depth_m']*options['mobile_fraction']*shear
        capacity = -maximum*np.expm1(-capacity/np.maximum(maximum,1.e-20))
    capacity = np.where((native+loose)>0.,capacity,0.)
    alpha = -np.expm1(-bed.dx/options['adjustment_length_m'])
    face_flux = lfilter([alpha],[1.,alpha-1.],capacity,axis=0)
    demand = face_flux * interval * bed.dx
    cover_move = np.minimum(demand,loose)
    native_move = np.minimum(np.maximum(demand-cover_move,0.),native)
    tags = cover * (cover_move/np.maximum(loose,1.e-300))
    cover -= tags
    np.put_along_axis(original,top,(native-native_move)[None],axis=0)
    first = np.take_along_axis(bed.first,top,axis=0)[0]
    np.put_along_axis(bed.first,top,np.where((native_move>0)&np.isnan(first),time,first)[None],axis=0)
    moved_native = np.zeros_like(original)
    np.put_along_axis(moved_native,top,native_move[None],axis=0)
    tags += moved_native
    cover[:,1:] += tags[:,:-1]
    if transverse is not None:
        # Split the same donor flux between aligned and diagonal downstream cells.
        # Transfer cannot cross the physical side walls or overdraw the donor.
        positive=tags[:,:-1,:-1]*np.maximum(transverse[:-1,:-1],0.)
        negative=tags[:,:-1,1:]*np.maximum(-transverse[:-1,1:],0.)
        lateral=positive-negative
        cover[:,1:,:-1]-=lateral
        cover[:,1:,1:]+=lateral
        cross_ledger[1:]+=lateral.sum(0)
        np.maximum(cover,0.,out=cover)
    return tags.sum(0), tags[:,-1].sum(1)


def splash_runout(points, bed, gx, gy, options):
    """After terminal capture, dissipate residual tangential energy by friction.

    Only splash-born grains enter. Roll dissipates energy over a horizontal
    distance capped by the specified number of grain diameters (pocket trapping).
    A particle can stop outside the tunnel, in which case it is counted at the bed.
    """
    xy = points[:,:2]
    slope = np.column_stack((bed.sample(gx,xy),bed.sample(gy,xy)))
    normal = np.column_stack((-slope,np.ones(len(points))))
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    velocity = points[:,3:6]
    tangent = velocity - np.sum(normal*velocity,axis=1)[:,None]*normal
    speed = np.linalg.norm(tangent,axis=1)
    direction = tangent/np.maximum(speed[:,None],1.e-12)
    retardation = 9.81*np.maximum(.05,options['rolling_friction']*normal[:,2]+direction[:,2])
    distance = np.minimum(speed**2/(2.*retardation),options['trapping_diameters']*points[:,9])
    return xy + direction[:,:2]*distance[:,None]
