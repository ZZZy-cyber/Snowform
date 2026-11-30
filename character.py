"""Shot units and motion interpolation shared by the mesh and the snow solver."""
import numpy as np

FPS, FRAMES = 24, 300
CUT = 6.70
ORIGIN = np.array([0.72, 0., 0.])
def smooth(a, b, x):
    u = np.clip((x-a)/(b-a), 0., 1.)
    return u*u*(3.-2.*u)

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def mix(a, b, t):
    return (1.-t)*np.asarray(a)+t*np.asarray(b)

