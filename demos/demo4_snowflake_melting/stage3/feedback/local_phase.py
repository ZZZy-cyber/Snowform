"""Local ice/liquid enthalpy replay on connected material patches of the frozen crystal.
The optical gains are measured from the same native checkpoint with/without liquid.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from radiative import S, BASE, OUT, spectrum

RHO_I, RHO_W, LATENT, KW = 917., 999.84, 333500., .56


def partition(v, f, owner, nc):
    p=v[f]
    area_z=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])[:,2]/2
    valid=owner>=0
    # Divergence theorem with F=(0,0,z); vertical internal cut faces contribute zero.
    vol=np.bincount(owner[valid],weights=(p[:,:,2].mean(1)*area_z)[valid],minlength=nc)
    return vol,area_z


def patches(idx, liquid, pitch, source="coherent_ice"):
    timeline=json.loads((S/f"run/{source}/timeline.json").read_text())["states"]
    row=next(x for x in timeline if x["index"]==idx)
    cell=np.load(BASE.parent/"cache/cells.npz")
    xy=cell["center_m"][:,:2]; nc=len(xy)
    geo=np.load(S.parent/row["geometry_file"]); v=geo["vertices_m"];f=geo["triangles"]; own=geo["surface_cell"]
    thermal=np.load(S.parent/row["thermal_file"])
    if np.min(thermal["temperature_K"])<273.1499:raise ValueError("local latent replay requires isothermal phase plateau")
    vi,az=partition(v,f,own,nc)
    # Outer projected contact envelope only. Cavity faces cancel in volume above.
    cover=(az>0)&(geo["air_pocket_id"]==0)&(own>=0)
    area=np.bincount(own[cover],weights=az[cover],minlength=nc)
    w=np.load(liquid);wv=w["water_vertices_m"];wf=np.vstack([w["water_triangles_air"],w["water_triangles_ice"]])
    wo=np.r_[w["air_source_cell"],own[w["contact_ice_face"]]]
    # Allocate overhanging free surfaces with no basal owner to their closest
    # basal column for this local heat experiment only.
    unknown=wo<0
    if unknown.any():wo[unknown]=cKDTree(xy).query(wv[wf[unknown],:2].mean(1))[1]
    vw,_=partition(wv,wf,wo,nc)
    topo=cell["neighbor_pair"];topo=topo[(area[topo]>0).all(axis=1)]
    u,t=topo.T;L=np.linalg.norm(xy[u]-xy[t],axis=1)
    G=coo_matrix((np.r_[L,L],(np.r_[u,t],np.r_[t,u])),shape=(nc,nc)).tocsr()
    P=np.load(OUT/f"s{idx:02d}_{pitch:g}um.npz")
    transport="coherent_transport_synced"
    trans=np.load(S/f"run/{transport}/states/state_{idx:04d}.npz")
    bank_order=np.argsort(-trans['pool_volume_m3'])
    patches=[];seeds=[]
    for j in bank_order:
        center=trans['pool_center_m'][j,:2]
        if any(np.linalg.norm(center-seed)<.60e-3 for seed in seeds):continue
        distance=np.linalg.norm(xy-center,axis=1); distance[area<=0]=np.inf
        seed=int(np.argmin(distance))
        ids=np.where(np.isfinite(dijkstra(G,indices=seed,directed=False,limit=.24e-3)))[0]
        mass=vi[ids].sum()*RHO_I;water=vw[ids].sum()*RHO_W;a=area[ids].sum()
        dw=P["dry_W"][0,ids].sum(); iw,ww=P["wet_W"][:,ids].sum(axis=1)
        if min(mass,water,a,dw,iw,ww)<=0:continue
        patches.append(dict(seed_cell=seed,center_xy_m=center.tolist(),material_cells=len(ids),projected_area_m2=a,
            initial_ice_kg=mass,initial_water_kg=water,dry_power_W=dw,wet_ice_power_W=iw,wet_water_power_W=ww))
        seeds.append(center)
        if len(patches)==3:break
    if len(patches)!=3:raise ValueError("could not obtain three separated wet supported patches")
    return patches


def replay(p,dt,duration):
    # Fixed footprint, no mass crossing the local boundary during this controlled replay.
    # Effective slabs preserve volume; initial per-medium gains are set by the mesh ray trace.
    alpha,w,_=spectrum()
    a=p["projected_area_m2"];cs=np.cos(np.deg2rad(23.))
    ci=np.sqrt(1-(cs/1.311)**2);cw=np.sqrt(1-(cs/1.333)**2)
    def spectral(mi,mw):
        ice=alpha[0]*mi/(RHO_I*a*ci);water=alpha[1]*mw/(RHO_W*a*cw)
        ai=-np.expm1(-ice);aw=-np.expm1(-water)
        return np.array([w@ai,w@(ai*np.exp(-water)),w@aw])
    m0=p["initial_ice_kg"];w0=p["initial_water_kg"]
    gains=np.array([p["dry_power_W"],p["wet_ice_power_W"],p["wet_water_power_W"]])/spectral(m0,w0)
    dry=m0; ice=m0; water=w0; qin=qloss=0.; rows=[]
    for j in range(round(duration/dt)+1):
        now=j*dt
        if j%max(1,round(1/dt))==0:
            rows.append(dict(t_s=now,dry_control_ice_kg=dry,ice_kg=ice,water_kg=water,
                input_J=qin,air_loss_J=qloss,latent_J=(m0-ice)*LATENT,
                energy_residual_J=qin-qloss-(m0-ice)*LATENT,mass_residual_kg=ice+water-m0-w0))
        if now>=duration or ice<=0 or dry<=0:break
        hi=water/(RHO_W*a)
        # Steady water heat balance: diffraction-scale relief is represented by the
        # initial ray gains. The air and long-wave reservoirs are at the melting point.
        Gi=KW*a/max(hi,1e-12);Ga=(14+4*.97*5.670374419e-8*273.15**3)*a
        pd=spectral(dry,0)[0]*gains[0];pi,pw=spectral(ice,water)[1:]*gains[1:]
        eta=Gi/(Gi+Ga)
        dm=dt*(pi+eta*pw)/LATENT
        if dm>=ice or pd*dt/LATENT>=dry:raise ValueError("reduce local experiment duration")
        ice-=dm;water+=dm;dry-=pd*dt/LATENT
        qin+=(pi+pw)*dt;qloss+=(1-eta)*pw*dt
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=int,required=True);parser.add_argument('--interface',type=Path,required=True)
    parser.add_argument('--source',default='coherent_ice');parser.add_argument('--pitch-um',type=float,default=8.);parser.add_argument('--duration',type=float,default=20.)
    args=parser.parse_args()
    result=[]
    for i,p in enumerate(patches(args.state,args.interface,args.pitch_um,args.source)):
        fine=replay(p,.05,args.duration); coar=replay(p,.10,args.duration);end=fine[-1];start=fine[0]
        d1=start['ice_kg']-end['ice_kg'];d0=start['ice_kg']-end['dry_control_ice_kg']
        p.update(local_duration_s=args.duration,coupled_extra_melt_ratio=d1/d0-1,
                 timestep_relative_melt_difference=abs(end['ice_kg']-coar[-1]['ice_kg'])/d1,
                 peak_abs_energy_residual_J=max(abs(x['energy_residual_J']) for x in fine),
                 peak_abs_mass_residual_kg=max(abs(x['mass_residual_kg']) for x in fine),
                 dry_melt_kg=d0,coupled_melt_kg=d1)
        assert p["peak_abs_energy_residual_J"]<1e-14 and p["timestep_relative_melt_difference"]<.001
        with (OUT/f"local_s{args.state:02d}_patch{i}.csv").open('w') as f:
            writer=csv.DictWriter(f,fieldnames=end.keys());writer.writeheader();writer.writerows(fine)
        result.append(p)
    (OUT/f"local_s{args.state:02d}.json").write_text(json.dumps(result,indent=2)+"\n")
    print([(p['seed_cell'],p['coupled_extra_melt_ratio']) for p in result])
if __name__=="__main__":main()
