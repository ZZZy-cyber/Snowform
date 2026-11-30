"""Replay the dilute phase in a saved transient flow; all cases share release events and random forcing."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
import numpy as np
from powder import sample,grain_step
from slider_powder import scatter_cloud,deposit,apply_edge_upwash
from snow_interface import SnowInterface,LEVEL


@dataclass(frozen=True)
class Trial:
    name: str
    retention: float=1.
    diameter_um: float=0.  # Zero uses each archived parcel's own diameter.
    radius_cells: float=1.
    shear_time_s: float=0.


class Flight:
    def __init__(self,trial,source,count):
        self.trial=trial
        self.diameter=source['diameter_m'].copy()
        if trial.diameter_um:self.diameter[:]=trial.diameter_um*1e-6
        n=len(self.diameter)
        self.pos=np.zeros((n,3));self.vel=np.zeros_like(self.pos);self.turb=np.zeros_like(self.pos)
        self.offset=np.zeros_like(self.pos)
        self.state=np.zeros(n,'B');self.owner=np.full(n,-1,int)
        self.rise=np.zeros(n);self.sample_peaks=[];self.landing=np.full(n,np.nan)
        self.states=np.zeros((count,n),'B');self.positions=np.zeros((count,n,3),'f')
        self.heights=np.zeros((count,2));self.mass=np.zeros((count,2))

    def advance(self,source,env,xs,body,interface,noise,new,step,dt,params):
        ids=np.flatnonzero(self.state==1)
        if len(ids):
            pitch,half,spacing,decay,loading=params
            origin,u,intensity=env
            coords=((self.pos[ids]-origin)/pitch).T
            if (coords<0).any() or (coords.T>=np.array(intensity.shape)-1).any():raise ValueError('Air domain exceeded')
            flow=np.stack([sample(component,coords) for component in u],axis=1)
            sigma=sample(intensity,coords)
            self.turb[ids]=decay*self.turb[ids]+noise[ids]*np.sqrt(1-decay**2)*sigma[:,None]
            apply_edge_upwash(flow,self.pos[ids],self.vel[ids],self.turb[ids],self.diameter[ids],
                              body,half,pitch,loading,self.trial.retention,self.trial.radius_cells,self.trial.shear_time_s)
            self.vel[ids]=grain_step(self.vel[ids],flow+self.turb[ids],self.diameter[ids],dt,loading)
            self.pos[ids]+=self.vel[ids]*dt
            on_bed=(interface.sample(self.pos[ids])>LEVEL+.025)|(self.pos[ids,2]<=0.)
            deposit(ids,self.pos,self.state,on_bed,body,half,xs,spacing,self.owner,self.offset)
            landed=ids[self.state[ids]==2];self.landing[landed]=step*dt
            flying=ids[self.state[ids]==1]
            self.rise[flying]=np.maximum(self.rise[flying],self.pos[flying,2]-source['birth_position'][flying,2])
        self.pos[new]=source['birth_position'][new];self.vel[new]=source['birth_velocity'][new];self.state[new]=1

    def frame(self,i,xs,body,source,interface,output,half):
        snow=(self.state==2)&(self.owner>=0)
        self.pos[snow]=xs[self.owner[snow]]+self.offset[snow]
        box=self.owner==-2;self.pos[box]=body[:3]+self.offset[box]
        matched=abs(source['birth_velocity'][:,2]-.5)<=.025
        self.sample_peaks.append((self.rise[matched]*1000).tolist())
        self.states[i]=self.state;self.positions[i]=self.pos
        pm=source['packet_mass'];air=self.state==1
        self.mass[i]=[pm[air].sum(),pm[self.state==2].sum()]
        if output is not None:
            scatter_cloud(output,i,self.pos[air],pm[air],self.diameter[air],interface=interface,
                          box=(body[:3],half),loading_density=source['loading_density'])
            if air.any():
                clearance=self.pos[air,2]-interface.top(self.pos[air])
                self.heights[i]=[np.quantile(clearance,.95),clearance.max()]

    def metrics(self,source,fps):
        mask=abs(source['birth_velocity'][:,2]-.5)<=.025
        src=source['birth_position'];born=source['birth_time']
        rise=np.maximum(0.,np.where(self.states==1,self.positions[:,:,2]-src[None,:,2],0.).max(0))
        within_band=(self.rise[mask]>=.0052)&(self.rise[mask]<=.0084)
        on_snow=(self.state==2)&(self.owner!=-2)
        time=np.argmax(self.states[:,on_snow]==2,axis=0)/fps
        assert on_snow.any()
        return dict(trial=vars(self.trial),matched=int(mask.sum()),rise_60hz_mm=np.median(rise[mask])*1000,
                    rise_240hz_mm=np.median(self.rise[mask])*1000,parcels_inside_two_observed_heights=int(within_band.sum()),
                    cohort_q25_q75_240hz_mm=(np.quantile(self.rise[mask],[.25,.75])*1000).tolist(),
                    individual_rise_240hz_mm=(self.rise[mask]*1000).tolist(),
                    individual_rise_60hz_mm=(rise[mask]*1000).tolist(),
                    flight_median_s=np.median(time-born[on_snow]),flight_p95_s=np.quantile(time-born[on_snow],.95),
                    arrival_p95_s=np.quantile(time,.95,method='inverted_cdf'),last_arrival_s=time.max(),
                    last_snow_substep_s=self.landing[on_snow].max(),flight_p95_substep_s=np.quantile(self.landing[on_snow]-born[on_snow],.95),
                    deposited_on_snow=int((self.owner>=0).sum()),on_block=int((self.owner==-2).sum()),
                    airborne_final=int((self.state==1).sum()),peak_suspended_mg=self.mass[:,0].max()*1e6)

    def save(self,source,output):
        fields={k:v for k,v in source.items() if k.startswith('birth_') or k in
                ('packet_id','parent','packet_mass','first_touch_time','loading_density','transport')}
        np.savez_compressed(output/'fines.npz',**fields,state=self.states,xyz=self.positions,diameter_m=self.diameter,
                            deposited_owner=self.owner,heights_m=self.heights,mass_history=self.mass,
                            landing_s=self.landing,max_rise_substep_m=self.rise,edge_model=json.dumps(vars(self.trial)))


def run(solid,archived,tape,trials,report,output=None):
    with np.load(archived) as f:source=dict(f)
    # This also guards against stale forcing with different random IDs or different bulk motion.
    with np.load(tape/'reference.npz') as captured:
        if str(captured['solid_sha256'])!=hashlib.sha256(solid.read_bytes()).hexdigest():
            raise ValueError('Recorded air fields and solid trajectory do not match')
        for key,digest in json.loads(str(captured['hashes'])).items():
            if hashlib.sha256(source[key].tobytes()).hexdigest()!=digest:
                raise ValueError(f'Release/trajectory mismatch in {key}')
        source['packet_id']=captured['packet_id']
    with np.load(solid) as f:
        x,vol,block=(f[k] for k in ('xyz','volume','cube'));meta=json.loads(str(f['meta']))
    cfg=meta['settings']['powder'];sub=cfg['air_substeps'];fps=meta['fps'];dt=1/(sub*fps)
    half=meta['settings']['cube']['edge_m']/2
    params=(cfg['air_pitch_m'],half,meta['reference_spacing_m'],np.exp(-dt/cfg['turbulence_memory_s']),float(source['loading_density']))
    n=len(source['packet_id']);birth_steps=np.rint(source['birth_time']/dt).astype(int)
    cases=[Flight(trial,source,len(x)) for trial in trials]
    if output is not None:output.mkdir(parents=True,exist_ok=True)
    interface=None;grid_samples=[];mask=abs(source['birth_velocity'][:,2]-.5)<=.025
    for i in range(len(x)):
        for k in range(1,sub+1) if i else ():
            step=(i-1)*sub+k;w=k/sub
            if step>birth_steps.max() and all((c.state==2).all() for c in cases):break
            xs=(1-w)*x[i-1]+w*x[i];volume=(1-w)*vol[i-1]+w*vol[i]
            body=(1-w)*block[i-1]+w*block[i]
            interface=SnowInterface(xs,volume)
            with np.load(tape/f'step_{step:04d}.npz') as data:
                env=(data['origin'],data['u'],data['intensity'])
                # Preserve the previous render's draws for every original airborne ID.
                # For newly extended flights, use common innovations keyed by step and persistent ID order.
                noise=np.random.default_rng([cfg['seed'],step]).normal(size=(n,3))
                recorded=np.searchsorted(source['packet_id'],data['ids'])
                np.testing.assert_array_equal(source['packet_id'][recorded],data['ids'])
                noise[recorded]=data['noise']
            new=np.flatnonzero(birth_steps==step)
            if len(new):
                observed=new[mask[new]]
                coords=((source['birth_position'][observed]-env[0])/params[0]).T
                for j,w_air in zip(observed,sample(env[1][2],coords)):
                    grid_samples.append((int(j),float(w_air)))
            for c in cases:c.advance(source,env,xs,body,interface,noise,new,step,dt,params)
        for c in cases:c.frame(i,x[i],block[i],source,interface,output if c is cases[-1] else None,half)
    result={c.trial.name:c.metrics(source,fps) for c in cases}
    for row in result.values():
        row['return_statistics_population']='Observed snow/floor landings within the 1.6 s record; remaining air and slider deposits excluded.'

    for c in cases:
        if c.trial.name=='previous' and c.trial.retention==1. and not c.trial.diameter_um:
            np.testing.assert_array_equal(c.states,source['state'])
            np.testing.assert_allclose(c.positions,source['xyz'],atol=1e-7,rtol=0)
    if output is not None:
        cases[-1].save(source,output)
        np.savez_compressed(output.parent/'cohort_peaks.npz',ids=np.flatnonzero(mask),
                            **{c.trial.name:np.asarray(c.sample_peaks) for c in cases})
    report_data=dict(cases=result,cohort_ids=np.flatnonzero(mask).tolist(),source_resolved_w_m_s=sorted(grid_samples),
                     source_donors=len(np.unique(source['parent'][mask])),vertical_speed_window_m_s=[.475,.525],
                     observed_trajectories=[dict(vertical_speed_m_s=.50,height_mm=8.4),dict(vertical_speed_m_s=.51,height_mm=5.2)],
                     gravity_only_cohort_median_mm=float(np.median(source['birth_velocity'][mask,2]**2/(2*9.81))*1000),
                     reference='Araoka & Maeno (1981), Table 1; two distinct wind-tunnel trajectories, no paired diameter.',
                     measurement='Maximum vertical rise from each release point while airborne. 240 Hz omits extrema between solver steps. Arrival and duration fields without substep in the name use the first output frame (60 Hz).')
    report.write_text(json.dumps(report_data,indent=2)+'\n')
    for name,r in result.items():
        print(name,'rise 60/240 Hz',*[round(r[k],2) for k in ('rise_60hz_mm','rise_240hz_mm')],
              'flight p95, arrival p95/last',*[round(r[k],3) for k in ('flight_p95_s','arrival_p95_s','last_arrival_s')],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('solid','archived','tape','config','report'):parser.add_argument(key,type=Path)
    parser.add_argument('--output',type=Path,help='Write rendered fields for the final trial in the file')
    args=parser.parse_args();settings=tomllib.loads(args.config.read_text())
    if 'edge_flow' in settings:
        trials=[Trial('previous'),Trial('revised',**settings['edge_flow'])]
    else:
        trials=[Trial(**v) for v in settings['trial']]
    run(args.solid,args.archived,args.tape,trials,args.report,args.output)
