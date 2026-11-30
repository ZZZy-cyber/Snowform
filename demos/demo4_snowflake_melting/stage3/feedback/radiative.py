"""Trace absorbed solar power through the actual ice/water interfaces for a feedback experiment."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

S=Path(__file__).resolve().parents[1]
BASE=S.parent/"stage2"
OUT=S/"run/feedback"
def read(p):return json.loads(p.read_text())
def optical_constants(path):
    return np.array([list(map(float,s.split())) for s in path.read_text().splitlines()
                     if s.strip() and s.strip()[0].isdigit()])

def spectrum():
    spec=np.loadtxt(BASE/"thermal/astm.csv",skiprows=2,delimiter=",")
    nm=spec[:,0];w=spec[:,3]*np.gradient(nm);w[[0,-1]]*=.5;w/=w.sum()
    alphas=[]
    for p in [BASE/"thermal/ice.yml",S/"feedback/water_hale_querry.yml"]:
        nk=optical_constants(p)
        ki=np.exp(np.interp(np.log(nm*.001),np.log(nk[:,0]),np.log(nk[:,2])))
        alphas.append(4*np.pi*ki/(nm*1e-9))
    raw=np.array(alphas)
    bins=np.floor(np.log(np.maximum(raw,1e-30))/.22).astype(int)
    _,group=np.unique(bins.T,axis=0,return_inverse=True);group=group.ravel()
    weight=np.bincount(group,weights=w)
    keep=weight>0
    alpha=np.array([np.bincount(group,weights=x*w)[keep] /weight[keep] for x in raw])
    weight=weight[keep]
    err=0.
    for hi in (0,15e-6,65e-6,110e-6):
        for hw in (0,5e-6,50e-6,300e-6):
            fine=w@(-np.expm1(-hi*raw[0]-hw*raw[1]))
            reduced=weight@(-np.expm1(-hi*alpha[0]-hw*alpha[1]))
            if fine>0:err=max(err,abs(reduced/fine-1.))
    assert err<.004
    return alpha,weight,err

def kernel():
    OUT.mkdir(exist_ok=True,parents=True)
    src=S/"feedback/trace.cpp"
    dll=OUT/("ray_feedback.dylib" if sys.platform=="darwin" else "ray_feedback.so")
    if not dll.exists() or dll.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(["c++","-std=c++17","-O3","-fPIC","-dynamiclib" if sys.platform=="darwin" else "-shared",
                        str(src),"-o",str(dll)],check=True)
    fn=ct.CDLL(str(dll)).trace
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS")
    fn.argtypes=[arr("f8"),arr("i4"),arr("i1"),arr("i4"),ct.c_int,ct.c_int,
                 arr("f8"),arr("f8"),arr("f8"),arr("f8"),ct.c_int,ct.c_double,ct.c_double,arr("f8"),arr("f8")]
    fn.restype=ct.c_int
    return fn

def run_rays(v,f,tags,owner,nc,sun,pitch,dni):
    alpha,weight,err=spectrum()
    power=np.zeros((2,nc+1)); stats=np.zeros(11)
    c=np.ascontiguousarray
    kernel()(c(v,"f8"),c(f,"i4"),c(tags,"i1"),c(owner,"i4"),len(f),nc,c(sun,"f8"),*alpha,weight,len(weight),
             pitch,dni,power,stats)
    assert abs(sum(stats[1:6])-stats[0])<max(2e-15,stats[0]*1e-10),stats
    return power,dict(zip(("intercepted_W","ice_W","water_W","escaped_W","untraced_W",
                           "subthreshold_paths_W","ray_count","truncated_rays","escaped_in_material_W","medium_mismatch_W","crossing_limit_W"),stats)),err

def test():
    # Unit slab normal incidence; all internal reflections give a geometric series at each wavelength.
    z=80e-6;a=.5e-3
    v=np.array([[-a,-a,0],[a,-a,0],[a,a,0],[-a,a,0],[-a,-a,z],[a,-a,z],[a,a,z],[-a,a,z]])
    f=np.array([[2,1,0],[3,2,0],[4,5,6],[4,6,7]])
    # Use a tiny non-vertical beam to define the perpendicular projection basis.
    k=np.array([1e-6,0,1.]);k/=np.linalg.norm(k)
    p,info,err=run_rays(v,f,np.ones(len(f)),np.zeros(len(f)),1,k,5e-6,100.)
    alpha,w,_=spectrum();R=((1.311-1)/(1.311+1))**2
    exact=info["intercepted_W"]*(1-R)*np.dot(w,-np.expm1(-alpha[0]*z)/(1-R*np.exp(-alpha[0]*z)))
    assert abs(p[0].sum()/exact-1)<1e-4
    result=dict(spectral_group_count=len(w),spectral_relative_absorption_quadrature_error=err,
                slab_relative_power_error=abs(p[0].sum()/exact-1),power=info)
    # Independent incoherent, two-layer Fresnel solution. A repeated water/ice
    # boundary or reversed normal would fail this per-medium absorption check.
    hz=30e-6
    vv=np.vstack([v,v[4:]+[0,0,hz]])
    ff=np.vstack([f[:2],np.array([[4,6,5],[4,7,6]]),np.array([[8,9,10],[8,10,11]])])
    p,stats,_=run_rays(vv,ff,[1,1,3,3,2,2],np.zeros(6),1,k,10e-6,100.)
    tw=np.exp(-alpha[1]*hz);ti=np.exp(-alpha[0]*z)
    rw=((1.333-1)/(1.333+1))**2;ri=R;rc=((1.333-1.311)/(1.333+1.311))**2
    gain=(1-rc)*tw/(1-rc*ri*ti**2)
    up=rc*tw+(1-rc)*ri*ti**2*gain
    dw=(1-rw)/(1-rw*tw*up)
    di=gain*dw
    expected=np.array([w@((1-ti)*di*(1+ri*ti)),w@((1-tw)*dw*(1+up))])*stats["intercepted_W"]
    relative=np.abs(p.sum(1)/expected-1)
    assert relative.max()<.001,relative
    result.update(two_layer_relative_ice_absorption_error=relative[0],two_layer_relative_water_absorption_error=relative[1])
    (OUT/"trace_slab_test.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

def scene(ice,liquid=None):
    v=ice["vertices_m"];f=ice["triangles"];owners=ice["surface_cell"]
    if liquid is None:return v,f,np.ones(len(f),"i1"),owners
    dry=~liquid["ice_wet"].astype(bool)
    wa=liquid["water_triangles_air"];wi=liquid["water_triangles_ice"]
    wv=liquid["water_vertices_m"]
    dv=liquid["dry_patch_vertices_m"] if "dry_patch_vertices_m" in liquid else np.empty((0,3))
    df=liquid["dry_patch_triangles"] if "dry_patch_triangles" in liquid else np.empty((0,3),"i4")
    di=liquid["dry_patch_source_face"] if "dry_patch_source_face" in liquid else np.empty(0,"i4")
    return (np.vstack([v,wv,dv]),
            np.vstack([f[dry],df+len(v)+len(wv),wa+len(v),wi+len(v)]),
            np.repeat(np.array([1,2,3],"i1"),[dry.sum()+len(df),len(wa),len(wi)]),
            np.r_[owners[dry],owners[di],liquid["air_source_cell"],owners[liquid["contact_ice_face"]]])

def frame(idx,liquid,pitch, source="coherent_ice"):
    row=next(x for x in read(S/f"run/{source}/timeline.json")["states"] if x["index"]==idx)
    cfg=read(BASE/"run/thermal/config.json");sun=cfg["source_direction_toward_sun"]
    n=len(np.load(BASE.parent/"cache/cells.npz")["tri_xy"])
    result={};powers={}
    with np.load(S.parent/row["geometry_file"]) as ice, np.load(liquid) as water:
        for key,data in (("dry",None),("wet",water)):
            p,stats,err=run_rays(*scene(ice,data),n,sun,pitch*1e-6,cfg["dni_peak_W_m2"]*row["sun_weight"])
            result[key]=stats;powers[key+"_W"]=p
    name=f"s{idx:02d}_{pitch:g}um"
    result.update(index=idx,physical_time_s=row["t_phys_s"],pitch_um=pitch,
                  interface_sha256=hashlib.sha256(liquid.read_bytes()).hexdigest(),ice_geometry_file=row["geometry_file"],
                  ice_sha256=hashlib.sha256((S.parent/row["geometry_file"]).read_bytes()).hexdigest())
    (OUT/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(OUT/(name+".npz"),**powers)
    print(json.dumps(result),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--state",type=int);parser.add_argument("--interface",type=Path)
    parser.add_argument("--pitch-um",type=float,default=12.)
    arg=parser.parse_args()
    if arg.test:test()
    else:frame(arg.state,arg.interface,arg.pitch_um)
