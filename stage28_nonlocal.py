"""Reference-volume damage integration. Layer filters never touch P2G/G2P."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def nonlocal_kernel(X, V, layer, material_id=None, R=.005):
    X = np.asarray(X, dtype=float)
    n = len(X)
    volumes = np.broadcast_to(np.asarray(V, dtype=float), (n,))
    layers = np.broadcast_to(layer, (n,))
    ids = np.broadcast_to(0 if material_id is None else material_id, (n,))
    if R <= 0 or n == 0 or np.any(volumes <= 0) or not np.isfinite(volumes).all():
        raise ValueError("positive radii and reference volumes required")
    tree = cKDTree(X)
    pairs = tree.sparse_distance_matrix(tree, R, output_type="coo_matrix")
    i, j, r = pairs.row, pairs.col, pairs.data
    keep = (r < R) & (layers[i] == layers[j]) & (ids[i] == ids[j])
    i, j, r = i[keep], j[keep], r[keep]
    w = volumes[j] * (1. - (r/R)**2)**2
    w /= np.bincount(i, weights=w, minlength=n)[i]
    return csr_matrix((w, (i, j)), shape=(n, n))


def visible_kernel(kernel, occluded):
    occluded = np.asarray(occluded, dtype=bool)
    if occluded.shape != kernel.data.shape:
        raise ValueError("one visibility flag per CSR entry")
    if not np.any(occluded):
        return kernel
    visible = kernel.copy()
    visible.data[occluded] = 0
    totals = np.asarray(visible.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("invalid occlusion: particle lost its own weight")
    visible.data /= np.repeat(totals, np.diff(visible.indptr))
    return visible


def build(X, V, layer, R=.005):
    return nonlocal_kernel(X, V, layer, R=R)
