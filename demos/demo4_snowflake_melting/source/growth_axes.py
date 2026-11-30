"""Transfer medial-axis tangents to the optical surface; the geometry stays in metres."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]


def write_axes():
    med=np.load(ROOT/'geometry/branch_medial_axis.npz')['xy_m']
    geo=np.load(ROOT/'geometry/crystal.npz')
    p=geo['vertices_m'][:,:2]
    tree=cKDTree(med)
    # Local PCA on an actual fork, quantized toward the three crystallographic axes.
    near=tree.query(med,k=27)[1]
    diff=med[near]-med[near].mean(axis=1)[:,None,:]
    eig,vec=np.linalg.eigh(np.einsum('nki,nkj->nij',diff,diff))
    a=np.arctan2(vec[:,1,1],vec[:,0,1])
    q=np.column_stack([abs(np.cos(a-np.deg2rad(ax)))**14 for ax in (-15,45,105)])
    w=q/q.sum(axis=1)[:,None]
    # Blend nearby vein orientations at branching points to avoid abrupt phase flips.
    dist,idx=tree.query(p,k=6)
    mix=1/np.maximum(dist,3e-6)
    weights=(w[idx]*mix[:,:,None]).sum(axis=1)/mix.sum(axis=1)[:,None]
    np.savez_compressed(ROOT/'geometry/optical_axes.npz',growth_axis_weights=weights.astype('f4'))


if __name__=='__main__':
    write_axes()
