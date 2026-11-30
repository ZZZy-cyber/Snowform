"""Matched SI domains, layers and loading for a Q1 / MPM study of opening fracture."""
import numpy as np

TENSION=dict(rho0=279.,E=1.e6,nu=.008,ft=1000.,c=4000.,mu=.4,Gc=.08,cap=3450.,H=13000.)
SLAB=dict(TENSION,ft=240.,Gc=.012)
WEAK=dict(rho0=130.,E=65000.,nu=.008,ft=1.e4,c=120.,mu=.4,Gc=.08,cap=120.,H=845.)
DIMS={'tension':(.20,.10,.02),'slope':(.32,.08,.02),'slope_tension':(.32,.08,.02)}

def layers(geometry):
    if geometry=='tension':return {0:TENSION.copy()}
    base=dict(WEAK,ft=75.,Gc=.012) if geometry=='slope_tension' else WEAK.copy()
    return {0:SLAB.copy(),1:base}

def layer_for(X,geometry):
    return np.zeros(np.shape(X)[:-1],dtype=int) if geometry=='tension' else (np.asarray(X)[...,1]<.02).astype(int)

def reference_quadrature(geometry):
    L,H,_=DIMS[geometry]
    # Equal physical volumes with 0.5 mm spacing in the initial coordinate system.
    dx=.0005
    x=(np.arange(round(L/dx))+.5)*dx
    z=(np.arange(round(H/dx))+.5)*dx
    return np.stack(np.meshgrid(x,z,indexing='ij'),axis=-1).reshape(-1,2)

def field_for(mode='uniform',seed=27,lengths=None,amplitude=None,defects=(),
              anisotropy=0.,geometry='tension',**kwargs):
    from stage27_field import SnowMaterialField
    slopes=geometry.startswith('slope')
    if lengths is None:lengths=(.035,.012 if slopes else .015)
    if amplitude is None:amplitude=.35 if slopes else .28
    f=SnowMaterialField(seed=seed,mode=mode,lengths_m=lengths,amplitude=amplitude,
                        defects=defects,anisotropy=anisotropy,layers=layers(geometry),**kwargs)
    if mode=='uniform' and not defects:return f
    support=reference_quadrature(geometry)
    return f.normalized(support,layer_id=layer_for(support,geometry))

def driving(t,geometry='tension',speed=.04):
    if geometry=='tension':return speed*min(1.,max(0.,t/.002))
    return 0.

def gravity(geometry):
    return (0.,0.) if geometry=='tension' else tuple(9.81*np.array([np.sin(np.deg2rad(35.)),-np.cos(np.deg2rad(35.))]))

