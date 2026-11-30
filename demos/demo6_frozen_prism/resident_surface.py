"""Device-resident marker density and six-connected air before the exact mesh Boolean."""
import cupy as cp
from cupyx.scipy import ndimage as ndi
import numpy as np

def density(p,edges,slices,ice,h,spacing):
    hist=cp.histogramdd(cp.asarray(p),bins=[cp.asarray(e) for e in edges])[0]
    ice=cp.asarray(ice)
    if bool(ice.any()):
        near=ndi.distance_transform_edt(ice,return_distances=False,return_indices=True)
        sub=hist[slices]
        sub[ice]=sub[tuple(near[:,ice])]
    return ndi.gaussian_filter(hist,1.3,mode='nearest')

def filled(field,inside,slices,level,spacing,pad):
    core=cp.zeros(field.shape,dtype=bool);inside=cp.asarray(inside)
    core[slices]=inside
    air=(field<level)&~core
    labels,_=ndi.label(air)
    ids=cp.unique(labels[:,:,-1]);vented=cp.isin(labels,ids[ids!=0])
    trapped=air&~vented
    # Each disconnected air label is already an entire sealed component.
    counts=cp.bincount(labels[trapped].ravel()) if bool(trapped.any()) else cp.zeros(1,dtype=cp.int64)
    stats=dict(rejected_components=int(cp.count_nonzero(counts)),rejected_void_m3=int(counts.sum())*spacing**3,
               largest_rejected_m3=int(counts.max())*spacing**3,liquid_air_bubble_primitives=0)
    clean=cp.where(trapped,level+.3,field)
    if bool(inside.any()):
        region=clean[slices];near=ndi.distance_transform_edt(inside,return_distances=False,return_indices=True)
        region[inside]=region[tuple(near[:,inside])]
    clean=cp.pad(clean,((pad,pad),(pad,pad),(pad,0)),mode='edge')
    return cp.asnumpy(cp.pad(clean,1).astype(cp.float32)),stats
