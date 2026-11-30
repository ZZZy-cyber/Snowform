"""Inlet mass and closed-wall secondary circulation for the full-width wind tunnel."""
import numpy as np
from scipy.special import ndtr, ndtri


class TunnelBoundary:
    def __init__(self, bed, cfg):
        options = cfg['boundary']
        self.rate = options.get('feed_g_m_s', 0.) * .001
        self.height = options.get('feed_height_m', .01)
        self.strength = options.get('circulation_ratio', 0.)
        self.seconds = options.get('feed_period_s', .1)
        self.wall_scale = options.get('wall_scale_m', .001)
        self.duct_height = options.get('duct_height_m', 1.)
        self.rolling_height = options.get('bed_direction_height_m', .000255)
        self.width = bed.shape[1] * bed.dx
        self.mid = bed.y.mean()
        self._donor = np.empty(bed.shape[0] * bed.shape[1], dtype=np.intp) if self.rate else None
        self.rng = np.random.default_rng(cfg['time']['seed'] + 71039)
        dt = cfg['time']['step_s']
        if not np.all(np.isfinite([self.rate, self.height, self.strength, self.seconds,
                                    self.wall_scale, self.duct_height, self.rolling_height])):
            raise ValueError('Nonfinite tunnel boundary parameter')
        if min(self.height, self.wall_scale, self.duct_height, self.rolling_height) <= 0 or self.rate < 0:
            raise ValueError('Boundary lengths must be positive and inlet mass flux nonnegative')
        self.cadence = round(self.seconds / dt)
        if self.cadence < 1 or not np.isclose(self.cadence * dt, self.seconds):
            raise ValueError('Inlet sampling period must be a positive multiple of the solver step')
        self.input = 0.
        if self.rate:
            # A separate tag follows incoming mass through every subsequent bed exchange.
            blank = np.zeros_like(bed.original[:1])
            bed.original = np.concatenate((bed.original, blank))
            bed.cover = np.concatenate((bed.cover, blank))
            bed.first = np.concatenate((bed.first, np.full_like(blank, np.nan)))
            bed.initial_mass = np.r_[bed.initial_mass, 0.]
            bed.thresholds = np.r_[bed.thresholds, bed.thresholds[0]]
        self.tag = len(bed.initial_mass) - 1

    def inlet(self, step, t, bed, cfg, surface, friction_ratio, fine_loading, fine_limits):
        if not self.rate or step % self.cadence:
            return None
        wind = cfg['wind']
        duration = max(0., min(t, wind['shutdown_s']) - max(t - self.seconds, wind['rise_s']))
        if duration == 0.:
            return None

        count = len(bed.y)
        xy = bed.xy[0].copy()
        xy[:, 0] = cfg['bed']['x_limits_m'][0] + 1.e-7
        xy[:, 1] += self.rng.uniform(-.5, .5, count) * bed.dx
        # Same size classes as the bed. Feeder mass data do not fix entry kinematics.
        bed_config = cfg['bed']
        fine = self.rng.random(count) < bed_config['fine_fraction']
        if 'coarse_median_um' in bed_config:
            median = bed_config['coarse_median_um']
            sigma = bed_config['coarse_log_sigma']
            limits = ndtr(np.log(np.array(bed_config['coarse_diameter_um']) / median) / sigma)
            coarse = median * 1.e-6 * np.exp(sigma * ndtri(self.rng.uniform(*limits, count)))
        else:
            coarse = 1.e-6 * self.rng.uniform(*bed_config['coarse_diameter_um'], count)
        diameter = np.where(fine, np.exp(self.rng.uniform(*np.log(fine_limits), count)), coarse)
        bed_height = bed.sample(surface, xy)
        clear_height = np.maximum(bed_config['roof_m'] - bed_height, .001)
        # Inverse CDF of an exponential distribution truncated at the tunnel roof.
        z = -self.height * np.log1p(-self.rng.random(count) * (-np.expm1(-clear_height / self.height)))
        z = np.maximum(z, .5 * diameter)
        mass = self.rate * self.width * duration
        self.input += mass
        result = np.zeros((count, 13))
        result[:, :2] = xy
        result[:, 2] = bed_height + z
        result[:, 3] = np.minimum(wind['speed_m_s'], .75 * friction_ratio * wind['speed_m_s'] / .4 *
                                  np.log1p(z / wind['roughness_m']))
        result[:, 9] = diameter
        result[:, 10] = np.where(fine, fine_loading, 917.)
        result[:, 11] = mass / count
        result[:, 12] = self.tag
        return result

    def cross_velocity(self, y, z, speed):
        """Derivatives of the same stream function as Domain::flow for airborne grains."""
        scale = .15 * self.width
        damping = np.exp(-z / self.wall_scale)
        g = z - self.wall_scale * (1. - damping)
        roof = np.maximum(1. - z / self.duct_height, 0.)
        envelope = np.exp(-z / scale)
        shape = envelope * ((1. - damping - g / scale) * roof**2 - 2 * g * roof / self.duct_height)
        phase = 2 * np.pi * (y-self.mid) / self.width
        transverse = -speed * self.strength * shape * np.sin(phase)
        vertical = speed * self.strength * (2*np.pi/self.width) * np.cos(phase) * g * envelope * roof**2
        return transverse, vertical

    def bed_direction(self, bed, shear, speed, rough):
        # Direction of rolling evaluated one equivalent grain diameter above the bed.
        transverse, _ = self.cross_velocity(bed.y, self.rolling_height, speed)
        stream = shear / .4 * np.log1p(self.rolling_height / rough)
        return np.clip(transverse[None, :] / np.maximum(stream, .02), -1., 1.)

    def aperture_mass(self, y, clearance, mass, bed):
        """Mass crossing at 10–150 mm above the local bed, in spanwise bins."""
        sensor = (clearance >= .01) & (clearance < .15)
        ymin = bed.y[0] - .5 * bed.dx
        bins = np.clip(((y[sensor] - ymin) / bed.dx).astype(int), 0, len(bed.y) - 1)
        return np.bincount(bins, weights=mass[sensor], minlength=len(bed.y))

    def joint_takeoff(self, release, ny):
        """Put the incoming-origin share on a bed parcel from the same cell and event."""
        i, j, tag, mass = release
        tracer = np.zeros_like(mass)
        incoming = np.flatnonzero(tag == self.tag)
        if len(incoming) == 0:
            return i, j, tag, mass, tracer
        tracer[incoming] = mass[incoming]
        native = np.flatnonzero(tag != self.tag)
        cells = i * ny + j
        self._donor[cells[incoming]] = -1
        self._donor[cells[native]] = native
        partners = self._donor[cells[incoming]]
        shared = partners >= 0
        dest = partners[shared]
        moved = incoming[shared]
        tracer[dest] = mass[moved]
        mass[dest] += mass[moved]
        keep = np.ones(len(i), dtype=bool)
        keep[moved] = False
        return i[keep], j[keep], tag[keep], mass[keep], tracer[keep]


def mass_by_origin(tags, mass, count, incoming=None):
    """Preserve bed origin in each balance, including when origins share a trajectory."""
    if incoming is None:
        return np.bincount(tags, mass, minlength=count)
    result = np.bincount(tags, mass - incoming, minlength=count)
    result[-1] += incoming.sum()
    return result
