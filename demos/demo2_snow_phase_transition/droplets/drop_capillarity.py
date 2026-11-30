"""Inertial/capillary first mode of a draining, axisymmetric water drop (SI)."""
import math


def surface_tension(temperature_c):
    """IAPWS R1-76(2014), pure water in equilibrium with vapour."""
    temperature = temperature_c + 273.15
    if not 248.15 <= temperature < 647.096:
        raise ValueError("Water temperature outside the surface tension model")
    reduced = 1 - temperature / 647.096
    return .2358 * reduced**1.256 * (1 - .625 * reduced)


def height_ratio(t, radius, cfg, sigma=None, *, xp):
    """q=h/(2R) for a volume-equivalent radius R. Integrate the linear log-height mode."""
    params = cfg['drop_capillarity']
    sigma = surface_tension(cfg['temperature_water_c']) if sigma is None else sigma
    if not 0 < params['apparent_contact_angle_deg'] < 180 or radius <= 0:
        raise ValueError("A sessile cap requires a finite contact angle and positive radius")
    cosine = math.cos(math.radians(params['apparent_contact_angle_deg']))
    density = cfg['water_density']
    beta = params['contact_decay_s_inv'] + 5 * params['viscosity_pa_s'] / (density * radius**2)
    speed = math.sqrt(2 * 9.81 * cfg['freefall_height_m'])
    velocity = -speed / (2 * radius)
    # E = 4*pi*sigma*R^2/3 * ((1-c)/q + (2+c)*q^2).
    # Curvature at the Young equilibrium and modal inertia m*(2R)^2.
    w2 = 1.5 * (2 + cosine) * sigma / (density * radius**3)
    eq = math.log((1 - cosine) / (2 * (2 + cosine))) / 3
    if sigma < 0 or beta < 0 or t < 0:
        raise ValueError("Invalid impact mode parameters")
    if w2 == 0:
        return xp.exp(velocity * (-xp.expm1(-2*beta*t)/(2*beta) if beta else t))
    initial = -eq
    slope = velocity + beta * initial
    discriminant = w2 - beta**2
    if abs(discriminant) <= 1e-10 * max(1., w2, beta**2):
        displacement = xp.exp(-beta*t) * (initial + slope*t)
    elif discriminant > 0:
        w = math.sqrt(discriminant)
        displacement = xp.exp(-beta*t) * (initial*xp.cos(w*t) + slope*xp.sin(w*t)/w)
    else:
        w = math.sqrt(-discriminant)
        displacement = ((initial+slope/w)*xp.exp((-beta+w)*t)
                        + (initial-slope/w)*xp.exp((-beta-w)*t))/2
    return xp.minimum(1., xp.exp(eq + displacement))


def cap_profile(xp, template, center, radius, volume, t, cfg, sigma=None):
    xy, z, _ = template
    q = height_ratio(t, radius, cfg, sigma, xp=xp)
    scale = (3 * volume / (4 * math.pi))**(1/3)
    h = 2 * q * scale
    a2 = 4 * scale**2 * (1/q - q*q) / 3
    rs = (a2 + h*h) / (2*h)
    zc = h-rs
    width = xp.where(zc >= 0, rs, xp.sqrt(a2))
    # The template is scaled isotropically to integrate a sphere exactly.
    # z/z[0] is cos(polar angle), including exact zero at the shared rim.
    root = xp.sqrt(xp.maximum(0., rs**2-width**2) + (width*z/z[0])**2)
    low = z[0] * xp.maximum(0., zc-root)
    high = z[0] * xp.maximum(0., zc+root)
    # Top and underside meet exactly on the same ring.
    high = xp.where(z == 0, low, high)
    return center + xy*width, low, high, xp.minimum(1., a2/width**2)


def place_cap(xp, profile, surface, faces, volume):
    xy, low, high, wet = profile
    anchor = (surface-low).max()
    shift = wet * (surface-anchor)
    bottom = anchor + low + shift
    # Local relief follows the wetted underside. Deep free surfaces screen
    # grain-scale relief; at the rim both sheets share the same displacement.
    depth = high-low
    top = anchor + high + shift*xp.exp(-depth/.00045)
    tri = faces[:len(faces)//2]
    edge1 = xy[tri[:,1]]-xy[tri[:,0]]
    edge2 = xy[tri[:,2]]-xy[tri[:,0]]
    area = .5*(edge1[:,0]*edge2[:,1]-edge1[:,1]*edge2[:,0])
    thick = xp.maximum(top-bottom, 0)
    raw = (area * thick[tri].mean(axis=1)).sum()
    thick *= volume/raw
    return xp.vstack((xp.column_stack((xy,bottom+thick)),xp.column_stack((xy,bottom)))).astype('f4')
