"""Select the implementation by the resident input array, never by device availability."""
import numpy as np

def arrays(a):
    if hasattr(a, '__cuda_array_interface__'):
        import cupy
        return cupy
    return np

def blur(a, sigma, mode='nearest'):
    if hasattr(a, '__cuda_array_interface__'):
        from cupyx.scipy.ndimage import gaussian_filter
    else:
        from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, mode=mode)
