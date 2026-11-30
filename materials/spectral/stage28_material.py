"""Three-dimensional snow material points with independent plastic and fracture state."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
import tomllib

import numpy as np
from stage28_nonlocal import nonlocal_kernel, visible_kernel

ROOT = Path(__file__).resolve().parent
MAT_NAMES = ('rho','E','nu','ft','Gc','R','e0','ef','c','friction','cap','hardening')
HISTORY_NAMES = tuple(f'CpInv_{i}{j}' for i in range(3) for j in range(3)) + (
    'alpha','gamma','pore_diss','shear_diss','kappa','damage','fracture_diss')


@lru_cache(maxsize=1)
def cards():
    return tuple(tomllib.loads((ROOT/'materials'/f'{name}.toml').read_text()) for name in
                 ('measured_snow_borstad2011','exploratory_weak_layer'))


def material_arrays(n, weak_mask=None, ft_scale=None, gc_scale=None):
    slab, weak = cards()
    aux = slab['exploratory']
    f = np.broadcast_to(1. if ft_scale is None else ft_scale,(n,))
    g = np.broadcast_to(1. if gc_scale is None else gc_scale,(n,))
    mask = np.broadcast_to(False if weak_mask is None else weak_mask,(n,)).astype(bool)
    if not (np.isfinite(f).all() and np.isfinite(g).all() and (f>0).all() and (g>0).all()):
        raise ValueError('finite positive strength and energy multipliers required')
    e0 = slab['elastic_limit_strain']
    ef = slab['softening_ductility_strain']
    out = np.empty((n,12))
    out[:] = [slab['density_kg_m3'],slab['young_modulus_pa'],slab['poisson_ratio'],
              slab['tensile_strength_pa'],slab['fracture_energy_j_m2'],slab['nonlocal_radius_m'],
              e0,ef,aux['shear_cohesion_pa'],aux['friction'],aux['cap_pa'],aux['hardening_pa']]
    out[:,3]*=f
    out[:,4]*=g
    out[:,6]=e0*f
    out[:,7]=.5*out[:,6]+(ef-.5*e0)*g/f
    if np.any(out[~mask,7]<=out[~mask,6]):
        raise ValueError('requested energy cannot support a finite exponential softening interval')
    aux=weak['exploratory']
    out[mask]=[weak['density_kg_m3'],weak['young_modulus_pa'],weak['poisson_ratio'],
               aux['tensile_strength_pa'],aux['opening_fracture_energy_j_m2'],slab['nonlocal_radius_m'],
               -1.,0.,weak['shear_strength_pa'],aux['friction'],aux['cap_pa'],aux['hardening_pa']]
    return out


def properties(layer, ft_factor=1., gc_factor=1.):
    layer=np.asarray(layer)
    if layer.ndim!=1 or np.any((layer!=0)&(layer!=1)):
        raise ValueError('layer must be a 1D array with slab=0, weak=1')
    return material_arrays(len(layer),layer==1,ft_factor,gc_factor)


def init_history(n):
    h=np.zeros((n,16))
    h[:,(0,4,8)]=1.
    return h


@lru_cache(maxsize=1)
def native():
    sources = [ROOT/name for name in ('stage28_material.cpp','stage28_material.hpp','slope_q26_volume.hpp')]
    digest=hashlib.sha256(b''.join(x.read_bytes() for x in sources)).hexdigest()[:16]
    libpath=Path(tempfile.gettempdir())/f'snow28_mat_{digest}.dylib'
    if not libpath.is_file():
        tmp=libpath.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(sources[0]),'-o',str(tmp)],check=True)
        os.replace(tmp,libpath)
    lib=ct.CDLL(str(libpath))
    p=ct.c_void_p
    lib.trial28.argtypes=[ct.c_int,p,p,p,p]
    lib.damage28.argtypes=[ct.c_int,p,p,p,p,ct.c_double]
    return lib


def _check_history(h):
    if h.ndim!=2 or h.shape[1]!=16 or h.dtype!=np.float64 or not h.flags.c_contiguous or not h.flags.writeable:
        raise ValueError('history must be writable contiguous float64 [n,16]')


class Trial:
    def __init__(self,a):
        self.raw=a
        self.tau=a[:,:9].reshape(-1,3,3)
        self.tau0=a[:,18:27].reshape(-1,3,3)
        self.eq=a[:,27]
        self.normal=a[:,28:31]
        self.elastic=a[:,31]
        self.tensile_energy=a[:,32]
        self.J=a[:,33]


def trial(F,material,history):
    _check_history(history)
    F=np.ascontiguousarray(F,dtype=float)
    m=np.ascontiguousarray(material,dtype=float)
    n=len(history)
    if F.shape!=(n,3,3) or m.shape!=(n,12):
        raise ValueError('expected F[n,3,3] and material[n,12]')
    a=np.empty((n,50))
    err=native().trial28(n,F.ctypes.data,m.ctypes.data,history.ctypes.data,a.ctypes.data)
    if err:
        raise ValueError(f'outside dry-snow domain or loss of elliptic metric at particle {err-1}')
    return Trial(a)


def apply_damage(nonlocal_eps,material,history,trial,terminal_traction_fraction=.01):
    _check_history(history)
    eq=np.ascontiguousarray(nonlocal_eps,dtype=float)
    m=np.ascontiguousarray(material,dtype=float)
    n=len(history)
    if eq.shape!=(n,) or m.shape!=(n,12) or len(trial.raw)!=n or not 0<=terminal_traction_fraction<1:
        raise ValueError('damage array size or terminal fraction invalid')
    err=native().damage28(n,eq.ctypes.data,m.ctypes.data,history.ctypes.data,
                          trial.raw.ctypes.data,terminal_traction_fraction)
    if err:
        raise ValueError(f'invalid nonlocal strain at particle {err-1}')
    return trial
