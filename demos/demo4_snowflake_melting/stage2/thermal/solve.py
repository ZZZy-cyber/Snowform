"""Conservative thin-crystal enthalpy experiment. Paths resolve relative to this file."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from radiation import Exposure
from microfront import Microfront

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
DEFAULT_OUT = STAGE/"run/thermal"
FROZEN = STAGE.parent

def read_json(path):
    return json.loads(path.read_text())

def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

class Domain:
    def __init__(self, cfg):
        frozen = read_json(FROZEN/"config/crystal.json")
        with np.load(FROZEN/"cache/cells.npz") as src:
            self.xy = src["xy_m"]
            self.tri = src["tri_xy"]
            self.top, self.bot = src["top_m"], src["bottom_m"]
            self.h = (self.top-self.bot)-(src["void_top_m"]-src["void_bottom_m"])
            self.area = sum(np.bincount(ids,src["projected_area_m2"]/3,minlength=len(self.xy))
                            for ids in self.tri.T)
            self.volume_reference = float(src["volume_m3"].sum())
        self.rho = frozen["ice_density_kg_m3"]
        self.cp, self.L = frozen["ice_heat_capacity_J_kgK"], frozen["latent_heat_J_kg"]
        self.Ti = frozen["initial_temperature_K"]
        self.mass = self.h*self.area*self.rho
        assert np.all(self.mass>0) and np.isclose(self.mass.sum()/self.rho,self.volume_reference,rtol=3e-12,atol=1e-22)
        # Counterclockwise boundary edges run with interior to their left.
        directed = np.concatenate([self.tri[:,[0,1]],self.tri[:,[1,2]],self.tri[:,[2,0]]])
        undirected = np.sort(directed,axis=1)
        edges, idx, counts = np.unique(undirected,axis=0,return_index=True,return_counts=True)
        self.boundary = directed[idx[counts==1]]
        bins = np.floor((self.xy-self.xy.min(axis=0))/(cfg["patch_pitch_um"]*1e-6)).astype(np.int64)
        same = np.all(bins[edges[:,0]]==bins[edges[:,1]],axis=1)
        edge = edges[same]
        graph = sparse.coo_matrix((np.ones(len(edge),np.uint8),edge.T),shape=(len(self.xy),len(self.xy)))
        self.ng,self.g = connected_components(graph,directed=False)
        self.M = self.sum(self.mass)
        cent = np.column_stack([self.sum(self.area*x)/self.sum(self.area) for x in self.xy.T])
        # Median dual lengths projected normal to the line joining neighboring patch centroids.
        # Each fine-triangle dual segment appears once. The length/thickness product is
        # the area for conservative Fourier exchange across a common patch boundary.
        tri_center = self.xy[self.tri].mean(axis=1)
        tri_h = self.h[self.tri].mean(axis=1)
        key, cond = [], []
        for a,b in [(0,1),(1,2),(2,0)]:
            i,j = self.tri[:,a],self.tri[:,b]
            left,right = self.g[i],self.g[j]
            mask = left!=right
            i,j,left,right=i[mask],j[mask],left[mask],right[mask]
            seg = (self.xy[i]+self.xy[j])*.5-tri_center[mask]
            delta = cent[right]-cent[left]
            cross = abs(seg[:,0]*delta[:,1]-seg[:,1]*delta[:,0])
            cond.append(cfg["ice_conductivity_W_mK"]*tri_h[mask]*cross/np.sum(delta**2,axis=1))
            key.append(np.minimum(left,right).astype(np.int64)*self.ng+np.maximum(left,right))
        uniq,ind = np.unique(np.concatenate(key),return_inverse=True)
        self.edge_i,self.edge_j = uniq//self.ng,uniq%self.ng
        self.G = np.bincount(ind,weights=np.concatenate(cond))

    def sum(self,values):
        return np.bincount(self.g,weights=values,minlength=self.ng)

    def laplacian(self, ice):
        i,j = self.edge_i,self.edge_j
        f = ice/self.M
        w = self.G*(2*f[i]*f[j]/np.maximum(f[i]+f[j],1e-100))
        diag = np.bincount(i,w,minlength=self.ng)+np.bincount(j,w,minlength=self.ng)
        return sparse.coo_matrix((np.r_[diag,-w,-w],
                        (np.r_[np.arange(self.ng),i,j],np.r_[np.arange(self.ng),j,i])),
                        shape=(self.ng,self.ng)).tocsr()


def solve_obstacle(A,b):
    """Backward-Euler heat solver with T<=0 and a non-negative latent reaction."""
    unconstrained = spsolve(A,b)
    active = unconstrained>0
    if not active.any():
        return unconstrained,np.zeros(len(b))
    for _ in range(40):
        T = np.zeros(len(b))
        free = ~active
        if np.any(free):
            T[free]=spsolve(A[free][:,free],b[free])
        reaction = b-A@T
        new = (active & (reaction>=-1e-16)) | (free & (T>1e-12))
        if np.array_equal(active,new):
            return np.minimum(T,0),np.where(active,np.maximum(reaction,0),0)
        active = new
    raise RuntimeError("Enthalpy complementarity has not converged")


def sun(cfg,t):
    q=np.clip((t-cfg["sunrise_start_s"])/cfg["sunrise_ramp_s"],0,1)
    return float(q*q*(3-2*q))


class Experiment:
    def __init__(self,cfg,out,write_fields=True):
        self.cfg, self.out, self.fields = cfg,out,write_fields
        self.d = d = Domain(cfg)
        self.rad = Exposure(d,cfg,out)
        self.front=Microfront(d,self.rad,cfg)
        self.M0 = d.mass.sum()
        self.ice = d.mass.copy()
        self.Tm = cfg["melting_point_K"]
        self.temp = np.full(d.ng,d.Ti-self.Tm)
        self.E0 = self.M0*d.cp*(d.Ti-self.Tm)
        self.Q = np.zeros(4)
        self.t = self.f = 0.
        self.rad_updates = []
        self.timeline,self.keys,self.ledger = [],{},[]
        self.events={}
        self.all_temperate=False
        self.saturated_solar_correction_J=0.
        self.last_dm = np.zeros_like(self.ice)
        self.last_dt = 0.
        self.exposure_time=np.full(len(d.mass),np.inf)
        self.exposure_fraction=np.full(len(d.mass),np.nan)
        self.update_exposure()
        if self.fields:
            self.out.joinpath("states").mkdir(exist_ok=True)
            np.savez_compressed(out/"domain.npz",xy_m=d.xy,node_mass0_kg=d.mass,node_area_m2=d.area,
                              node_net_thickness0_m=d.h,thermal_patch_id=d.g,
                              thermal_edge_i=d.edge_i,thermal_edge_j=d.edge_j,G0_W_K=d.G,
                              sun_direction_toward_source=self.rad.s,
                              spectral_path_m=self.rad.path,spectral_absorptance=self.rad.absorption)
        (self.out/"config.json").write_text(json.dumps(dict(cfg,source_direction_toward_sun=self.rad.s.tolist(),
                ice_density_kg_m3=d.rho,ice_heat_capacity_J_kgK=d.cp,latent_heat_J_kg=d.L,
                initial_temperature_K=d.Ti),indent=2)+"\n")
        self.collect()

    def update_exposure(self):
        d,r=self.d,self.rad
        fr=self.ice/d.mass
        rec=r.refresh(fr)
        rec.update(t_phys_s=self.t,melt_fraction=self.f,absorbing_area_m2=float(r.effective_area(fr).sum()))
        rec["effective_absorptance"]=rec["absorbing_area_m2"]/rec["illuminated_projected_m2"]
        self.rad_updates.append(rec)
        self.last_refresh_f=self.f

    def boundary(self, live):
        c,r=self.cfg,self.rad
        emiss_h=4*c["longwave_emissivity"]*5.670374419e-8*self.Tm**3
        return [self.d.sum(c["air_transfer_W_m2K"]*r.air_area*live),
                self.d.sum(c["snow_gap_transfer_W_m2K"]*r.snow_area*live),
                self.d.sum(emiss_h*r.radiative_area*live)]

    def step(self,dt):
        d=self.d
        if self.f-self.last_refresh_f >= self.cfg["radiation_refresh_fraction"]:
            self.update_exposure()
        w=(sun(self.cfg,self.t)+4*sun(self.cfg,self.t+dt*.5)+sun(self.cfg,self.t+dt))/6
        fnode=self.ice/d.mass
        solar=self.rad.effective_area(fnode)*self.cfg["dni_peak_W_m2"]*w
        S=d.sum(solar)
        was_temperate=self.all_temperate
        if was_temperate:
            T=self.temp
            # All reservoirs at Tm and all occupied patches at Tm: Fourier and film fluxes vanish.
            reaction=S
            qboundary=np.zeros(3)
        else:
            M=d.sum(self.ice)
            H=self.boundary(self.ice>0)
            B=sum(H)
            delta=np.array([self.cfg[k]-self.Tm for k in
                            ("air_temperature_K","snow_boundary_temperature_K","longwave_environment_K")])
            cap=M*d.cp/dt
            diag=cap+B
            diag[M==0]=1.
            A=d.laplacian(M)+sparse.diags(diag)
            b=cap*self.temp+S+sum(k*h for k,h in zip(delta,H))
            T,reaction=solve_obstacle(A,b)
            qboundary=np.array([h@(k-T) for k,h in zip(delta,H)])*dt
            if np.max(np.abs(T[M>0]))<1e-11 and np.all(delta==0):
                self.all_temperate=True
        if np.any(reaction):
            if was_temperate:
                qfront=self.front.flux(fnode,solar)
            else:
                # Keep source-local absorption for the positive latent part. Only net
                # lateral/boundary input beyond a patch's own solar source needs further allocation.
                local_scale=np.divide(np.minimum(reaction,S),S,out=np.zeros_like(S),where=S>0)
                qfront=solar*local_scale[d.g]
                extra=np.maximum(reaction-S,0)
                area=self.rad.interface_area*(self.ice>0)
                denom=d.sum(area)
                qfront+=area*np.divide(extra,denom,out=np.zeros_like(extra),where=denom>0)[d.g]
            requested=qfront*dt
            used,unused=self.front.route(fnode,requested,self.ice*d.L)
            dm=np.where(used>=self.ice*d.L,self.ice,np.minimum(self.ice,used/d.L))
            self.front.oversaturation_J+=unused.sum()
        else:
            dm=np.zeros_like(self.ice)
            unused=np.zeros(d.ng)
        self.last_dm=dm; self.last_dt=dt
        dry=(self.ice>0)&(dm==self.ice)
        if dry.any():
            i,j=self.front.ei,self.front.ej
            adjacent=np.unique(np.r_[i[dry[j]],j[dry[i]]])
            fresh=adjacent[(self.ice[adjacent]>dm[adjacent])&np.isinf(self.exposure_time[adjacent])]
            self.exposure_time[fresh]=self.t+dt
            self.exposure_fraction[fresh]=fnode[fresh]
        self.ice -= dm
        # Exhaustion during a time step truncates single-pass solar absorption for that step.
        surplus=float(unused.sum())
        self.saturated_solar_correction_J+=surplus
        self.temp=T
        self.Q+=np.r_[S.sum()*dt-surplus,qboundary]
        self.t+=dt
        self.f=1.-self.ice.sum()/self.M0
        self.collect()

    def row(self):
        d=self.d
        water=float(self.M0-self.ice.sum())
        sensible=float(d.sum(self.ice)@self.temp*d.cp)
        H=sensible+water*d.L
        residual=H-self.E0-self.Q.sum()
        return dict(t_phys_s=self.t,melt_fraction=self.f,ice_mass_kg=float(self.ice.sum()),
                    water_mass_kg=water,T_min_K=float(self.Tm+self.temp.min()),T_max_K=float(self.Tm+self.temp.max()),
                    T_mass_mean_K=float(self.Tm+sensible/(self.ice.sum()*d.cp)),enthalpy_J=H,
                    solar_J=float(self.Q[0]),air_J=float(self.Q[1]),snow_gap_J=float(self.Q[2]),
                    longwave_J=float(self.Q[3]),net_external_J=float(self.Q.sum()),
                    sensible_change_J=sensible-self.E0,latent_J=water*d.L,energy_residual_J=float(residual),
                    mass_residual_kg=float((self.ice+(d.mass-self.ice)).sum()-self.M0))

    def collect(self):
        self.ledger.append(self.row())

    def save(self,label=None):
        if not self.timeline or self.t!=self.timeline[-1]["t_phys_s"]:
            idx=len(self.timeline)
            path=f"states/state_{idx:04d}.npz"
            entry=dict(index=idx,file=path if self.fields else None,t_phys_s=self.t,melt_fraction=self.f,sun_weight=sun(self.cfg,self.t),
                       dni_W_m2=sun(self.cfg,self.t)*self.cfg["dni_peak_W_m2"])
            if self.fields:
                d=self.d
                water=d.mass-self.ice
                T=self.temp[d.g]
                np.savez_compressed(self.out/path,t_phys_s=np.float64(self.t),ice_fraction=self.ice/d.mass,
                             ice_mass_kg=self.ice,water_mass_kg=water,temperature_K=T+self.Tm,
                             enthalpy_J=self.ice*d.cp*T+water*d.L,heat_capacity_J_K=self.ice*d.cp,
                             absorbed_solar_W=self.rad.effective_area(self.ice/d.mass)*entry["dni_W_m2"],
                             melt_source_kg_s=(self.last_dm/self.last_dt if self.last_dt else self.last_dm))
            self.timeline.append(entry)
        if self.fields:
            temp=self.out/"front_history.tmp.npz"
            np.savez_compressed(temp,exposure_time_s=self.exposure_time,exposure_fraction=self.exposure_fraction)
            temp.replace(self.out/"front_history.npz")
        if label:
            self.keys[label]=self.timeline[-1]["index"]
        write_json(self.out/"timeline.json",dict(states=self.timeline,key_states=self.keys,
                                     source_direction_toward_sun=self.rad.s.tolist(),events=self.events))

    def run(self,stop_fraction=.50,stop_s=None,controls=False):
        c=self.cfg
        self.save("initial")
        next_fraction=c["phase_sample_interval"]
        sunrise=c["sunrise_start_s"]
        ramp=c["sunrise_ramp_s"]
        warm_review=sunrise+ramp/5
        landmarks=sorted({sunrise,sunrise+c["warming_step_s"],sunrise+3*ramp/35,
                          warm_review,sunrise+3*ramp/7,sunrise+ramp})
        stop_s=stop_s or c["max_simulation_s"]
        while self.t < stop_s-1e-7 and self.f < stop_fraction:
            if self.all_temperate:
                power=self.ledger[-1]["solar_J"]-self.ledger[-2]["solar_J"]
                rate=max(power/(self.last_dt or 1),1e-10)
                dt=min(c["latent_step_max_s"], c["latent_step_fraction"]*self.M0*self.d.L/rate)
                if self.f > 0.002:
                    target=min(next_fraction,stop_fraction)
                    # Land close to requested observation percentages by estimating time only.
                    # The ensuing enthalpy update still computes the physical mass.
                    dt=min(dt,max(.04,(target-self.f)*self.M0*self.d.L/rate*1.00002))
            elif controls and not c["dni_peak_W_m2"] and self.t>120:
                dt=min(100.,stop_s-self.t)
            else:
                dt=c["warming_step_s"]
            dt=min(dt,stop_s-self.t)
            if landmarks:
                dt=min(dt,landmarks[0]-self.t)
            self.step(dt)
            if landmarks and abs(self.t-landmarks[0])<1e-7:
                point=landmarks.pop(0)
                if point==c["sunrise_start_s"]:
                    self.events["sunrise_start_s"]=self.t
                elif point==warm_review and not self.f:
                    self.save("sun_warming")
                self.save()
            if self.f>1e-13 and "first_positive_melt_s" not in self.events:
                self.events["first_positive_melt_s"]=self.t
                self.save()
            if self.f>=c["first_measurable_fraction"] and "first_melt" not in self.keys:
                self.events["first_measurable_melt_s"]=self.t
                self.save("first_melt")
            if self.f>=next_fraction-1e-8:
                label={10:"melt10",30:"melt30",50:"melt50"}.get(round(next_fraction*100))
                self.save(label)
                next_fraction+=c["phase_sample_interval"]
                if label:
                    print(label,round(self.t,3),self.f,flush=True)
        self.save()
        if self.f>=stop_fraction-1e-8 and abs(stop_fraction-.5)<1e-10:
            self.save("melt50")
        with (self.out/"ledger.csv").open("w") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(self.ledger[0]))
            writer.writeheader(); writer.writerows(self.ledger)
        report=dict(initial_mass_kg=self.M0,initial_ice_volume_m3=self.M0/self.d.rho,
                    patches=self.d.ng,nodes=len(self.ice),steps=len(self.ledger)-1,final=self.ledger[-1],
                    max_abs_energy_residual_J=max(abs(x["energy_residual_J"]) for x in self.ledger),
                    max_abs_mass_residual_kg=max(abs(x["mass_residual_kg"]) for x in self.ledger),
                    max_step_melt_fraction=max(np.diff([x["melt_fraction"] for x in self.ledger])),
                    microfront_max_superheat_K=self.front.max_superheat,
                    microfront_max_power_residual_W=self.front.max_power_error,
                    microfront_max_CG_iterations=max(self.front.iterations,default=0),
                    peak_DNI_W_m2=c["dni_peak_W_m2"],ASTM_direct_integral_W_m2=self.rad.full_dni,
                    total_substep_saturation_shortwave_correction_J=self.saturated_solar_correction_J,
                    exposure_updates=self.rad_updates,events=self.events,key_states=self.keys)
        write_json(self.out/"summary.json",report)
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"physical_config.json")
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--no-fields",action="store_true")
    parser.add_argument("--stop-fraction",type=float,default=.50)
    parser.add_argument("--stop-s",type=float)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    sim=Experiment(read_json(args.config),args.out.resolve(),not args.no_fields)
    result=sim.run(args.stop_fraction,args.stop_s,controls=args.no_fields)
    print(json.dumps(dict(wall_s=time.monotonic()-start,final=result["final"],key_states=sim.keys),indent=2))

if __name__=="__main__":
    main()
