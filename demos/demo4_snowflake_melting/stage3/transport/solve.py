"""Transport Stage 2 liquid reservoirs on moving, connected residual ice surfaces."""
import argparse
import csv
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from support import D4,S2,S3,read,atomic_json,Material,Support,lap
from hydraulic import wet_conductance,equilibrate,wet_groups
from bridges import bridges

def agg(q,field):
    ok=q['live']
    return np.bincount(q['label'][ok],field[ok],minlength=q['ng'])

def remap(volume,old,now,minor,max_path,trace=None,route=None):
    """Route water on a receding material site through previously wet solid neighbors.
    Search is geodesic before support loss. No cross-gap nearest-point fallback."""
    v=volume.copy()
    orphan=(v>0)&~now['live']
    if not orphan.any():
        return v,0.,0.,0.,0.
    loose=isolated=mapped=furthest=0.
    if old is not None:
        survive=old['live']&now['live']
        if survive.any():
            distance,_,nearest=dijkstra(old['graph'],indices=np.flatnonzero(survive),min_only=True,return_predecessors=True,limit=max_path)
            ok=orphan&np.isfinite(distance)&(nearest>=0)&~minor
            if ok.any():
                mapped=float(v[ok].sum());furthest=float(distance[ok].max())
                if route is not None:
                    route.append((np.flatnonzero(ok),nearest[ok],v[ok].copy(),distance[ok]))
                np.add.at(v,nearest[ok],v[ok]);v[ok]=0.
    orphan=(v>0)&~now['live']
    if trace is not None:
        trace[0][orphan&minor]+=v[orphan&minor]
        trace[1][orphan&~minor]+=v[orphan&~minor]
    isolated=float(v[orphan&minor].sum())
    loose=float(v[orphan&~minor].sum())
    v[orphan]=0.
    return v,isolated,loose,mapped,furthest

def reconstruct_depth(q,V):
    """Limited linear water depth within each geodesic FV patch, exactly conserving its volume."""
    A=q['A']; depth=V/A
    i,j=q['pi'],q['pj'];n=len(A)
    dx=q['center'][j,:2]-q['center'][i,:2]
    dd=depth[j]-depth[i]
    w=q["width"]/np.maximum(q["dist"],1e-8)**2
    def both(x):
        return np.bincount(i,x,minlength=n)+np.bincount(j,x,minlength=n)
    xx=both(w*dx[:,0]**2);xy=both(w*dx[:,0]*dx[:,1]);yy=both(w*dx[:,1]**2)
    bx=both(w*dx[:,0]*dd);by=both(w*dx[:,1]*dd)
    det=xx*yy-xy**2;valid=det>1e-30
    gx=np.divide(yy*bx-xy*by,det,out=np.zeros(n),where=valid)
    gy=np.divide(xx*by-xy*bx,det,out=np.zeros(n),where=valid)
    low=depth.copy();high=depth.copy()
    np.minimum.at(low,i,depth[j]);np.minimum.at(low,j,depth[i])
    np.maximum.at(high,i,depth[j]);np.maximum.at(high,j,depth[i])
    ok=q['live'];lab=q['label'][ok]
    dr=q['point'][ok,:2]-q['center'][lab,:2]
    local=(depth[lab]+gx[lab]*dr[:,0]+gy[lab]*dr[:,1]).clip(low[lab],high[lab])
    vol=np.zeros(len(ok));vol[ok]=q['area'][ok]*local
    norm=agg(q,vol)
    vol[ok]*=np.divide(V,norm,out=np.zeros_like(V),where=norm>0)[lab]
    return vol

def pressures(sup,cfg):
    layers=sup.side_surfaces
    for q in layers:
        sign=q['sign']
        # Compliance of a shallow pinned circular interface, p=8 gamma * mean_depth / R².
        # Use the local material half-width and the physically resolved curvature footprint.
        # The lower bound corresponds to a curvature observation diameter; no site locations enter.
        R=np.sqrt(cfg['curvature_filter_m']**2+(2*q['halfwidth'])**2)
        q["R"]=R
        q["slope"]=8*cfg['gamma_N_m']/R**2
        tilt=np.clip(1-q['Ap']/q['A'],0,1)
        # Area-weighted convex cross curvature of a wet edge/filament encourages drainage
        # toward wider, less curved surroundings; local out-of-plane terrain supplies signed curvature.
        q["wrap_curvature"]=tilt/np.maximum(q['halfwidth']+cfg['roughness_resolution_m'],8e-6)
        q["p0"]=cfg["gamma_N_m"]*(q['curvature']+q["wrap_curvature"])+cfg["rho_kg_m3"]*cfg["g_m_s2"]*q['center'][:,2]
    A=np.r_[layers[0]['A'],layers[1]['A']]
    slope=np.r_[layers[0]['slope'],layers[1]['slope']];p0=np.r_[layers[0]['p0'],layers[1]['p0']]
    a,b=layers;n0=a['ng'];rc=(a['rim']>0)&(b['rim']>0)
    ii=a['label'][rc];jj=b['label'][rc]+n0
    pairs,inv=np.unique(ii.astype('i8')*len(A)+jj,return_inverse=True)
    rim_dist=np.maximum(np.linalg.norm(a['point'][rc]-b['point'][rc],axis=1),8e-6)
    # Vertical wall strip, dual width = twice its split wall area divided by its physical height.
    rim_shape=np.bincount(inv,2*np.minimum(a['rim'][rc],b['rim'][rc])/rim_dist**2)
    i=np.r_[a['pi'],b['pi']+n0,pairs//len(A)];j=np.r_[a['pj'],b['pj']+n0,pairs%len(A)]
    dist=np.r_[a['dist'],b['dist'],np.full(len(pairs),np.median(rim_dist) if len(rim_dist) else 8e-6)]
    shape=np.r_[a['shape'],b['shape'],rim_shape]
    if sup.extra_seam is not None:
        nd,width,xyz=sup.extra_seam
        upper=a['label'][nd];lower=b['label'][nd]
        ok=(upper>=0)&(lower>=0)&(width>0)
        upper,lower,w,point=upper[ok],lower[ok],width[ok],xyz[ok]
        through=np.maximum(8e-6,np.linalg.norm(a['center'][upper]-point,axis=1)+np.linalg.norm(b['center'][lower]-point,axis=1))
        k,ix=np.unique(upper.astype('i8')*len(A)+lower+n0,return_inverse=True)
        sh=np.bincount(ix,w/through);wd=np.bincount(ix,w)
        i=np.r_[i,k//len(A)]; j=np.r_[j,k%len(A)];dist=np.r_[dist,wd/sh];shape=np.r_[shape,sh]
    return A,p0,slope,i,j,dist,shape

class Transport:
    def __init__(self,mat,cfg,out,save_fields=True,trace_out=None,flux_out=None):
        self.mat,self.cfg,self.out=mat,cfg,out
        self.prev=None;self.last_geom=None
        self.save_fields=save_fields;self.trace_out=trace_out;self.flux_out=flux_out
        if flux_out:flux_out.mkdir(exist_ok=True,parents=True)
        self.sink_trace=[np.zeros(mat.n),np.zeros(mat.n)]
        if trace_out:trace_out.mkdir(exist_ok=True,parents=True)
        self.node_water=[np.zeros(mat.n),np.zeros(mat.n)]
        self.water0=np.zeros(mat.n);self.ice0=None;self.time=0.
        self.detached=self.unresolved=0.
        self.next_id=1;self.old_pool=[np.zeros(mat.n,'i4'),np.zeros(mat.n,'i4')]
        self.ledger=[];self.timeline=[]

    def classify(self,layers,V):
        cfg=self.cfg
        raw=[]
        film=[]
        for side,(q,vol) in enumerate(zip(layers,V)):
            h=vol/q['A'];free,labels,cap=wet_groups(q,h,cfg)
            fn=reconstruct_depth(q,vol)
            safe=q['live'];lab=q['label'][safe]
            prefix=q['area'][safe]*np.minimum(cap[lab],np.divide(fn[safe],q['area'][safe]))
            excess=np.zeros_like(fn);excess[safe]=np.maximum(fn[safe]-prefix,0)
            # Keep patch interface allocation consistent with actual reconstructed nodal excess.
            over=np.zeros(len(fn),bool);over[safe]=free[lab]>0
            excess[~over]=0
            groups=np.full(len(fn),-1,'i4');groups[safe]=labels[lab]
            order=np.argsort(groups,kind='stable')
            sorted_group=groups[order]
            splits=np.r_[0,1+np.flatnonzero(sorted_group[1:]!=sorted_group[:-1]),len(groups)]
            for lo,hi in zip(splits[:-1],splits[1:]):
                if sorted_group[lo]<0:continue
                ids=order[lo:hi];ids=ids[excess[ids]>0]
                if not len(ids):continue
                vs=excess[ids];v=float(vs.sum())
                min_contact_volume=(np.pi*.5*np.tan(np.deg2rad(cfg["young_deg"])/2))*((2*8e-6)**3)
                if v<min_contact_volume:continue
                xyz=q['point'][ids]
                center=vs@xyz/v
                # A seed on the actual wet material nearest the connected volume centroid.
                seed=ids[np.argmin(np.linalg.norm(xyz-center,axis=1))]
                raw.append(dict(side=side,ids=ids,volumes=vs,center=q['point'][seed],
                                node=int(seed),volume=v))
            film.append(fn)
        # Persistent Eulerian catchment IDs are matched by mass-bearing material overlap.
        taken=set()
        for pool in sorted(raw,key=lambda x:-x["volume"]):
            side=pool['side'];ids=pool['ids'];amount=pool['volumes']
            prior=self.old_pool[side][ids]
            weights=np.bincount(prior,amount)
            available=[int(i) for i in np.argsort(-weights) if i and weights[i]>0 and i not in taken]
            ident=available[0] if available else self.next_id
            if not available:self.next_id+=1
            taken.add(ident);pool['id']=ident
            film[side][ids]-=amount
        label=[np.zeros(self.mat.n,'i4'),np.zeros(self.mat.n,'i4')]
        for p in raw:label[p['side']][p['ids']]=p['id']
        self.old_pool=label
        return film,raw

    def step(self,r):
        cfg=self.cfg;rho=cfg['rho_kg_m3']
        with np.load(D4/r["thermal_file"]) as x:
            water=x['water_mass_kg'];ice=x['ice_mass_kg']
        delta=water-self.water0
        if self.ice0 is not None:
            np.testing.assert_allclose(delta,self.ice0-ice,rtol=0,atol=5e-26)
        assert delta.min()>=-3e-26
        before=self.prev
        sup=before if r["geometry_file"]==self.last_geom else Support(self.mat,r,cfg)
        layers=sup.side_surfaces
        A,p0,slope,i,j,dist,shape=pressures(sup,cfg)
        dt=r["t_phys_s"]-self.time
        moved=retreat=geolength=0.
        prev_layers=before.side_surfaces if before else [None,None]
        cur_area=layers[0]['area']+layers[1]['area']
        share=np.divide(layers[0]['area'],cur_area,out=np.full(len(cur_area),.5),where=cur_area>0)
        if before:
            old_area=sum(q['area'] for q in prev_layers)
            use=(cur_area==0)&(old_area>0)
            share[use]=prev_layers[0]['area'][use]/old_area[use]
        V=[];src=[];retreat_log=[]
        for side,q in enumerate(layers):
            old=prev_layers[side]
            vs=self.node_water[side];new=delta*(share if side==0 else 1-share)/rho
            amounts=[]
            for origin,vals in enumerate([vs,new]):
                interval_move=[]
                bound,un,free,mapped,far=remap(vals,old,q,sup.minor_supported,cfg['max_receding_path_m'],self.sink_trace,interval_move if self.flux_out else None)
                for a,b,v,d in interval_move:
                    retreat_log.append((side,origin,a,b,v,d))
                self.unresolved+=un;self.detached+=free;retreat+=mapped;geolength=max(geolength,far)
                amounts.append(agg(q,bound))
            V.append(amounts[0]);src.append(amounts[1])
        V=np.concatenate(V);src=np.concatenate(src)
        initial=V.copy() if self.flux_out else None
        flux_log=[]
        nstep=cfg['lateral_hydraulic_substeps']
        energy_drop=0.
        for substep in range(nstep):
            V+=src/nstep
            if not V.any():continue
            G=wet_conductance(i,j,V,A,dist,shape,cfg['mu_Pa_s'],np.deg2rad(cfg['advancing_deg']),cfg['roughness_resolution_m'])
            Vprev=V
            V,flux,pressure,edge_vol=equilibrate(V,A,p0,slope,i,j,G,dt/nstep)
            energy_drop+=float(np.sum((Vprev-V)*(p0+.5*slope*(Vprev+V)/A)))
            moved+=flux
            if self.flux_out:
                a,b,value=edge_vol;positive=value>0
                flux_log.append((substep,a[positive],b[positive],value[positive]))
        if self.flux_out:
            self.write_flux(r,layers,initial,src,V,flux_log,retreat_log)
        vol=[V[:layers[0]['ng']],V[layers[0]['ng']:]]
        self.node_water=[reconstruct_depth(q,v) for q,v in zip(layers,vol)]
        film,pools=self.classify(layers,vol)
        bridge,checks=bridges(layers,pools,film,self.node_water,cfg)
        details=self.persist(r,water,ice,delta,film,pools,bridge,layers,checks)
        details.update(routed_edge_volume_m3=moved,retreat_routed_volume_m3=retreat,
                       max_retreat_geodesic_m=geolength,viscous_potential_drop_J=energy_drop,
                       largest_residual_shell_share=sup.main_solid_share,current_shells=sup.external_components,
                       sealed_surfaces_excluded=sup.closed_cavities)
        self.ledger.append(details)
        self.timeline.append(dict(index=r['index'],t_phys_s=r["t_phys_s"],melt_fraction=r["melt_fraction"],file=f"states/state_{r['index']:04d}.npz"))
        atomic_json(self.out/'timeline.json',dict(states=self.timeline,ready_count=len(self.timeline)))
        self.prev=sup;self.last_geom=r["geometry_file"];self.ice0=ice;self.water0=water;self.time=r["t_phys_s"]
        if r['index'] in (6,18,38,58):print(r['index'],{k:details[k] for k in ['film_kg','pool_bank_kg','bridge_bank_kg','pool_count','bridge_count']},flush=True)
        return details

    def write_flux(self,row,layers,start,source,end,fluxes,retreat):
        def cat(seq,dtype):
            return np.concatenate(seq).astype(dtype,copy=False) if len(seq) else np.empty(0,dtype)
        a=cat([v[1] for v in fluxes],"i4");b=cat([v[2] for v in fluxes],"i4")
        flow=cat([v[3] for v in fluxes],"f8")
        residual=end-(start+source+np.bincount(b,flow,minlength=len(end))-np.bincount(a,flow,minlength=len(end)))
        scale=max(float(end.sum()),1e-20)
        if np.max(abs(residual))>max(4e-13*scale,1e-27):raise ArithmeticError("Hydraulic divergence residual")
        label0=layers[0]['label'];label1=layers[1]['label'].copy()
        label1[label1>=0]+=layers[0]['ng']
        data=dict(t_phys_s=row['t_phys_s'],state_index=row['index'],upper_material_patch=label0,
            lower_material_patch=label1,patch_center_m=np.vstack([l['center'] for l in layers]),
            patch_start_m3=start,patch_source_increment_m3=source,patch_end_m3=end,
            substep=cat([np.full(len(x[1]),x[0]) for x in fluxes],"i2"),
            from_patch=a,to_patch=b,transferred_m3=flow,max_patch_divergence_residual_m3=np.max(abs(residual)),
            retreat_side=cat([np.full(len(z[2]),1-2*z[0]) for z in retreat],"i1"),
            retreat_source_kind=cat([np.full(len(z[2]),z[1]) for z in retreat],"i1"),
            retreat_from_node=cat([z[2] for z in retreat],"i4"),retreat_to_node=cat([z[3] for z in retreat],"i4"),
            retreat_m3=cat([z[4] for z in retreat],"f8"),retreat_geodesic_m=cat([z[5] for z in retreat],"f8"))
        np.savez_compressed(self.flux_out/f"flux_{row['index']:04d}.npz",**data)

    def persist(self,r,water,ice,delta,film,pools,bridges,layers,checks):
        file=self.out/'states'/f"state_{r['index']:04d}.npz"
        data={}
        for key,field,typ in [('pool_id','id','i4'),('pool_node','node','i4'),('pool_volume_m3','volume','f8')]:
            data[key]=np.array([p[field] for p in pools],dtype=typ)
        data['pool_side']=np.array([1-2*p['side'] for p in pools],dtype='i1')
        data['pool_center_m']=np.array([p['center'] for p in pools]).reshape(-1,3)
        # Remaining material footprint of each bank, with a constructive local origin for every m³.
        data["pool_source_offsets"]=np.r_[0,np.cumsum([len(p['ids']) for p in pools])].astype('i4')
        data["pool_source_node"]=np.concatenate([p['ids'] for p in pools]).astype('i4') if pools else np.empty(0,'i4')
        data["pool_source_volume_m3"]=np.concatenate([p['volumes'] for p in pools]) if pools else np.empty(0,'f8')
        def bfield(field,dtype="f8"):
            return np.array([b[field] for b in bridges],dtype=dtype)
        data.update(bridge_id=bfield('id','i4'),bridge_node_a=bfield('a','i4'),bridge_node_b=bfield('b','i4'),
                    bridge_center_a_m=bfield('pa').reshape(-1,3),bridge_center_b_m=bfield('pb').reshape(-1,3),
                    bridge_side=bfield('side','i1'),bridge_volume_m3=bfield('v'),bridge_share_a_m3=bfield('va'),
                    bridge_share_b_m3=bfield('vb'),bridge_pool_a_id=bfield('ia','i4'),bridge_pool_b_id=bfield('ib','i4'))
        ids=[np.flatnonzero(v>0) for v in film]
        data.update(film_node=np.concatenate(ids).astype('i4'),film_side=np.repeat([1,-1],[len(s) for s in ids]).astype('i1'),
                    film_volume_m3=np.concatenate([v[node] for v,node in zip(film,ids)]),
                    film_xyz_m=np.vstack([q['point'][node] for q,node in zip(layers,ids)]),
                    film_area_m2=np.concatenate([q['area'][node] for q,node in zip(layers,ids)]),
                    t_phys_s=np.float64(r['t_phys_s']),state_index=np.int32(r['index']))
        tmp=file.with_suffix(".tmp.npz")
        if self.save_fields:
            np.savez_compressed(tmp,**data);tmp.replace(file)
        if self.trace_out:
            un,free=self.sink_trace
            np.savez_compressed(self.trace_out/f"sinks_{r['index']:04d}.npz",t_phys_s=r['t_phys_s'],
                    unresolved_node=np.flatnonzero(un).astype('i4'),unresolved_volume_m3=un[un>0],
                    detached_node=np.flatnonzero(free).astype('i4'),detached_volume_m3=free[free>0])
        rho=self.cfg['rho_kg_m3'];film_kg=rho*data['film_volume_m3'].sum()
        pool_kg=rho*data['pool_volume_m3'].sum();bridge_kg=rho*data['bridge_volume_m3'].sum()
        residual=float(ice.sum()+film_kg+pool_kg+bridge_kg+(self.detached+self.unresolved)*rho-(self.mat.initial_mass))
        if abs(residual)>1e-16:raise RuntimeError(f"water transport mass residual {residual:.4g} kg at {r['index']}")
        return dict(index=r['index'],t_phys_s=r['t_phys_s'],ice_kg=float(ice.sum()),melt_source_kg=float(delta.sum()),
                    cumulative_water_kg=float(water.sum()),film_kg=film_kg,pool_bank_kg=pool_kg,bridge_bank_kg=bridge_kg,
                    detached_kg=self.detached*rho,unresolved_kg=self.unresolved*rho,outflow_kg=0.,
                    mass_residual_kg=residual,pool_count=len(pools),bridge_count=len(bridges),**checks)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).parent/'config.json')
    parser.add_argument('--out',type=Path,default=S3/'run/transport')
    parser.add_argument('--end',type=int,default=58,help='Last canonical state ID to simulate')
    parser.add_argument('--canonical-only',action='store_true')
    parser.add_argument('--timeline',type=Path,help='Alternative chronological source + ice geometry index')
    parser.add_argument('--wait-input-s',type=float,default=0.,help='Wait this many seconds for each pending producer checkpoint')
    args=parser.parse_args();cfg=read(args.config)
    out=args.out;out.mkdir(exist_ok=True,parents=True);(out/'states').mkdir(exist_ok=True)
    atomic_json(out/'config.json',cfg)
    if args.timeline:
        states=read(args.timeline)['states']
    elif (S3/'run/sunrise/timeline.json').exists() and not args.canonical_only:
        states=read(S3/'run/sunrise/timeline.json')['states']
    else:
        tt=read(S2/'run/thermal/timeline.json')['states'];gg=read(S2/'run/geometry/timeline.json')['states']
        states=[dict(row,thermal_file='stage2/run/thermal/'+row['file'],geometry_file='stage2/run/geometry/'+g['file']) for row,g in zip(tt,gg)]
    mat=Material(cfg['patch_spacing_m'])
    with np.load(S2/'run/thermal/domain.npz') as d:mat.initial_mass=float(d['node_mass0_kg'].sum())
    sim=Transport(mat,cfg,out,trace_out=out/'sink_trace',flux_out=out/'flux');start=time.monotonic()
    count=0
    while count < len(states):
        r=states[count]
        sim.step(r)
        count+=1
        if r['index']==args.end:break
        if args.timeline and count==len(states):
            deadline=time.monotonic()+args.wait_input_s
            states=read(args.timeline)['states']
            while count==len(states) and time.monotonic()<deadline:
                time.sleep(min(2.,max(0.,deadline-time.monotonic())))
                states=read(args.timeline)['states']
    if sim.timeline[-1]['index']!=args.end:
        raise ValueError(f"Input history ended at {sim.timeline[-1]['index']}, before requested state {args.end}")
    with (out/'ledger.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(sim.ledger[0]));w.writeheader();w.writerows(sim.ledger)
    atomic_json(out/'summary.json',dict(states=len(sim.ledger),wall_s=time.monotonic()-start,final=sim.ledger[-1],
               max_mass_residual_kg=max(abs(x['mass_residual_kg']) for x in sim.ledger)))
if __name__=='__main__':main()
