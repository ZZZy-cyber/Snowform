"""Frozen column graph for transport from solar absorption in ice to its melting surfaces."""
import ctypes
import numpy as np

class Microfront:
    def __init__(self,domain,exposure,config):
        self.d, self.r, self.cfg = domain,exposure,config
        d=domain
        self.theta=np.zeros(len(d.xy))
        self.iterations=[]
        self.max_superheat=0.
        self.max_power_error=0.
        self.oversaturation_J=0.
        self.max_nodal_clip_ratio=0.
        edges=[]; shape=[]
        xyz=d.xy[d.tri]
        centers=xyz.mean(axis=1)
        for i,j in [(0,1),(1,2),(2,0)]:
            edges.append(np.sort(d.tri[:,[i,j]],axis=1))
            seg=(xyz[:,i]+xyz[:,j])*.5-centers
            delta=xyz[:,j]-xyz[:,i]
            cross=np.abs(seg[:,0]*delta[:,1]-seg[:,1]*delta[:,0])
            shape.append(cross/np.sum(delta**2,axis=1))
        unique,inv=np.unique(np.concatenate(edges),axis=0,return_inverse=True)
        self.ei,self.ej=np.ascontiguousarray(unique[:,0]),np.ascontiguousarray(unique[:,1])
        self.edge_shape=np.bincount(inv,np.concatenate(shape))
        self.fn=exposure.lib.front_flux
        fp=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
        ip=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
        self.fn.argtypes=[ctypes.c_int,ctypes.c_int,ip,ip,fp,fp,fp,fp,ctypes.c_double,ctypes.c_double,
                          fp,fp,ctypes.POINTER(ctypes.c_double)]
        self.fn.restype=ctypes.c_int
        self.router=exposure.lib.route_heat
        self.router.argtypes=[ctypes.c_int,ctypes.c_int,ip,ip,fp,fp,fp,fp,fp]
        self.router.restype=None

    def flux(self,frac,power):
        if self.cfg.get("direct_absorption_only",False):
            return power
        flux=np.empty(len(power))
        peak=ctypes.c_double()
        it=self.fn(len(self.d.xy),len(self.ei),self.ei,self.ej,self.edge_shape,self.d.h*frac,
                   self.r.interface_area,power,self.cfg["ice_conductivity_W_mK"],
                   self.cfg.get("center_to_interface_depth_factor",2.),flux,self.theta,ctypes.byref(peak))
        if it<0 or it>900:
            raise RuntimeError(f"sub-thickness conductance solve did not converge: {it}")
        self.max_superheat=max(self.max_superheat,peak.value)
        self.iterations.append(it)
        self.max_power_error=max(self.max_power_error,abs(flux.sum()-power.sum()))
        if abs(flux.sum()-power.sum())>max(2e-12*power.sum(),7e-15):
            raise RuntimeError(f"thin-plate power residual {flux.sum()-power.sum()}")
        return flux

    def route(self,f,requested,available):
        excess=np.maximum(requested-available,0.)
        used=np.minimum(requested,available)
        if excess.sum()>1e-20:
            room=available-used
            self.router(len(f),len(self.ei),self.ei,self.ej,self.edge_shape,self.d.h*f,room,excess,used)
        return used,excess
