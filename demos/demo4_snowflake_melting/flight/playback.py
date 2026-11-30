"""Interpolate the cached SI rigid transform at a flight time without running a solver."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

RUN=Path(__file__).resolve().parents[1]/'run/motion'


def interpolate(cache,times):
    t=cache['t_phys_s']
    times=np.clip(np.asarray(times,float),t[0],t[-1])
    flat=times.reshape(-1)
    out={'t_phys_s':flat}
    i=np.searchsorted(t,flat,side='right')-1
    j=np.minimum(i+1,len(t)-1)
    frac=np.divide(flat-t[i],t[j]-t[i],out=np.zeros_like(flat),where=j!=i)
    for key in ('com_m','linear_velocity_m_s','angular_velocity_world_rad_s'):
        out[key]=cache[key][i]+frac[:,None]*(cache[key][j]-cache[key][i])
    rr=Slerp(t,Rotation.from_quat(cache['quaternion_wxyz'][:,[1,2,3,0]]))(flat)
    out['quaternion_wxyz']=rr.as_quat()[:,[3,0,1,2]]
    for k in range(1,len(flat)):
        if out['quaternion_wxyz'][k]@out['quaternion_wxyz'][k-1]<0:out['quaternion_wxyz'][k]*=-1
    out['position_m']=out['com_m']-rr.apply(cache['mass_center_local_m'])
    for k in ('min_clearance_m','contact_count','clearance_is_exact','state_code'):
        out[k]=cache[k][i]
    return out


def sample_flight(t_phys_s,cache_path=None):
    """Return scalar or batch SI pose; status/clearance use the preceding solved sample."""
    with np.load(cache_path or RUN/'substeps.npz') as d:
        requested=np.asarray(t_phys_s,float)
        stamps=d['t_phys_s']
        following=np.minimum(np.searchsorted(stamps,requested),len(stamps)-1)
        # A decimal event such as 0.875 may differ from its native summed clock
        # by a few femtoseconds. Preserve exact event-side classification.
        exact=np.where(abs(stamps[following]-requested)<1e-12,stamps[following],requested)
        result=interpolate(d,exact)
    if np.ndim(t_phys_s)==0:return {k:v[0] for k,v in result.items()}
    return result
