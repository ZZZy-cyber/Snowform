"""Nonlocal tensile driving strain restricted by load-carrying material.

The kernel is normalized by reference volume, with the existing visibility mask.
Lost neighbor weight is returned to the receiver, giving a convex local
complement at a traction-free boundary. The softening/coupon energy is unchanged
for a homogeneous strain field; no damaged state is reset on installation.
"""
import numpy as np


def supported_drive(kernel, local_strain, damage, kind):
    if kind == "reference":
        return kernel @ local_strain

    tensile_stiffness_fraction = ((damage < 1 - 8*np.finfo(float).eps).astype(float)
                                 if kind == 'failed_only' else (1 - damage)**2)
    supported_weight = kernel @ tensile_stiffness_fraction
    neighbor_strain = kernel @ (tensile_stiffness_fraction * local_strain)
    mean_strain = neighbor_strain + (1 - supported_weight) * local_strain
    if kind in ("support", "failed_only"):
        return np.maximum(mean_strain, 0.)

    if kind == "local_energy":
        # Control variant: the receiving point must also supply the tensile drive.
        return np.maximum(0., np.minimum(mean_strain, local_strain))
    raise ValueError(f"unknown damage neighborhood: {kind}")
