"""Open-outlet wind tunnel: exposed-bed erosion, saltation, drifting fines and redeposition."""
import argparse
import json
from pathlib import Path
import tomllib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from powder import grain_step
from slider_powder import projected_loading


def wind_speed(t,wind):
    rise=np.clip(t/wind['rise_s'],0.,1.)
    fall=np.clip(1.-(t-wind['shutdown_s'])/wind['fall_s'],0.,1.)
    return wind['speed_m_s']*rise*fall


def topo_response(h,dx,periodic_y=False):
    """Linear potential-flow perturbation over terrain, plus a sheltered lee wake."""
    smooth=gaussian_filter(h,1.1,mode=('reflect','wrap') if periodic_y else 'reflect')
    nx,ny=h.shape
    kx=2*np.pi*np.fft.fftfreq(2*nx,dx)[:,None]
    ysize=ny if periodic_y else 2*ny
    ky=2*np.pi*np.fft.rfftfreq(ysize,dx)[None,:]
    wave=np.hypot(kx,ky);wave[0,0]=1.
    spectrum=np.fft.rfft2(smooth,s=(2*nx,ysize),axes=(0,1))
    def term(kernel):
        return np.fft.irfft2(spectrum*kernel,s=(2*nx,ysize),axes=(0,1))[:nx,:ny]
    speedup=np.clip(1+term(kx*kx/wave),.65,1.55)
    side=np.clip(term(kx*ky/wave),-.35,.35)
    line=np.arange(nx)[:,None]*dx*np.tan(np.deg2rad(14.))
    shield=np.maximum.accumulate(smooth+line,axis=0)-line-smooth
    exposure=.12+.88*np.exp(-np.maximum(shield,0.)/.024)
    gx,gy=np.gradient(smooth,dx)
    return speedup*exposure,side*exposure,gx,gy


class Bed:
    def __init__(self,solid,cfg):
        par=cfg['bed'];self.dx=par['dx_m']
        self.column_modulus=cfg.get('series_column_modulus_pa')
        self.x=np.arange(*par['x_limits_m'],self.dx)+.5*self.dx
        self.y=np.arange(*par['y_limits_m'],self.dx)+.5*self.dx
        self.xy=np.stack(np.meshgrid(self.x,self.y,indexing='ij'),-1)
        self.shape=self.xy.shape[:2];self.origin=self.xy[0,0]
        self.area=self.dx**2
        if 'flat_benchmark' in cfg:
            lab=cfg['flat_benchmark']
            self.rho=lab['density_kg_m3']
            self.initial_h=np.full(self.shape,lab['initial_depth_m'])
        else:
            with np.load(solid) as f:
                pts=f['xyz'][0];mass=f['mass'];settings=json.loads(str(f['meta']))['settings']
                self.rho=settings['pile']['density_kg_m3']
                if cfg.get('series_column_volume'):
                    if f['material_hash'].item() != cfg['material_hash']:
                        raise ValueError('Wind-bed and transport material revisions differ')
                    self.rho=float(mass.sum()/f['volume'][0].sum())
            # Bilinear deposition of the original, stationary MPM mass to bed columns.
            ij=(pts[:,:2]-self.origin)/self.dx
            base=np.floor(ij).astype(int);frac=ij-base
            cell=np.zeros(self.shape)
            for a,b in ((0,0),(0,1),(1,0),(1,1)):
                idx=base+[a,b];w=np.prod(np.where([a,b],frac,1-frac),axis=1)
                np.add.at(cell,tuple(idx.T),mass*w)
            cell=gaussian_filter(cell,par.get('initial_filter_cells',.82));cell[cell<cell.max()*1e-5]=0.
            cell*=mass.sum()/cell.sum()
            self.initial_h=cell/(self.rho*self.area)
        edges=np.r_[0,par['layer_edges_m'],np.inf]
        self.original=np.array([np.clip(self.initial_h-low,0.,high-low)*self.rho*self.area for low,high in zip(edges[:-1],edges[1:])])
        self.initial_mass=self.original.sum(axis=(1,2))
        self.cover=np.zeros_like(self.original)
        self.first=np.full(self.original.shape,np.nan)
        self.violation_kg=0.
        self.thresholds=np.asarray(par['threshold_m_s'])
        self.aero_efficiency=par.get('aerodynamic_source_efficiency',1.)
        if not 0 <= self.aero_efficiency <= 1:
            raise ValueError('Aerodynamic source efficiency must be between 0 and 1')
        self.fixed_transport_scale=par.get('fixed_transport_scale',False)
        self.threshold_factor=None
        self.deposit_factor=None
        if 'native_threshold_cv' in par or 'deposit_threshold_cv' in par:
            # Spatially persistent variability in native intergranular bonding.
            # Keep this independent of the wind and entrainment random stream.
            draw=np.random.default_rng(cfg['time']['seed']+194)
            field=gaussian_filter(draw.normal(size=self.shape),
                                  np.asarray(par['bond_lengths_m'])/self.dx,mode='reflect')
            active=self.initial_h>.005
            field=(field-field[active].mean())/field[active].std()
            self.threshold_factor=1.+par.get('native_threshold_cv',0.)*np.clip(field,-2.,2.)
            if 'deposit_threshold_cv' in par:
                deposit=gaussian_filter(draw.normal(size=self.shape),
                                        np.asarray(par['bond_lengths_m'])/self.dx,mode='reflect')
                deposit=(deposit-deposit.mean())/deposit.std()
                self.deposit_factor=1.+par['deposit_threshold_cv']*np.clip(deposit,-2.,2.)
        if len(self.thresholds)!=len(self.original):raise ValueError('One threshold per layer is required')

    def column_height(self, total):
        height=total/(self.rho*self.area)
        if self.column_modulus is not None:
            # Elastic equilibrium of a column about its preloaded state. The mean
            # change of vertical stress is half the change of surface mass times g.
            height=height*(1.-.5*9.81*self.rho*(height-self.initial_h)/self.column_modulus)
        return height

    def height(self):
        return self.column_height(self.original.sum(0)+self.cover.sum(0))

    def sample(self,field,xy):
        return map_coordinates(field,((xy-self.origin)/self.dx).T,order=1,mode='nearest',prefilter=False)

    def relax_cover(self,angle,creep=0.):
        """Move only loose redeposits down oversteep faces, retaining their depth tags."""
        limit=self.dx*np.tan(np.deg2rad(angle))*self.area*self.rho
        total=self.original.sum(0)+self.cover.sum(0)
        for _ in range(2):
            for axis in (0,1):
                for parity in (0,1):
                    a=[slice(None),slice(None)];b=a.copy()
                    a[axis]=slice(parity,-1,2);b[axis]=slice(parity+1,None,2)
                    a,b=tuple(a),tuple(b)
                    change=total[a]-total[b]
                    for src,dst,sign in ((a,b,1),(b,a,-1)):
                        store=self.cover[(slice(None),*src)]
                        loose=store.sum(0)
                        drop=np.maximum(sign*change,0.)
                        move=np.minimum(loose,.5*np.maximum(0.,drop-limit)+creep*np.minimum(drop,limit))
                        fraction=np.divide(move,loose,out=np.zeros_like(move),where=loose>0)
                        tags=store*fraction
                        self.cover[(slice(None),*src)]-=tags
                        self.cover[(slice(None),*dst)]+=tags
                        total[src]-=move;total[dst]+=move
        return self.column_height(total)

    def relax_simultaneous(self,angle,creep):
        """Simultaneous downhill fluxes. A donor shares its loose mass across all faces."""
        limit=self.dx*np.tan(np.deg2rad(angle))*self.area*self.rho
        native=self.original.sum(0)
        for _ in range(2):
            loose=self.cover.sum(0)
            total=native+loose
            demand=np.zeros_like(total)
            fluxes=[]
            for di,dj,weight in ((1,0,2/3),(0,1,2/3),(1,1,1/6),(1,-1,1/6)):
                a=(slice(None,-1) if di else slice(None),
                   slice(None,-1) if dj==1 else slice(1,None) if dj==-1 else slice(None))
                b=(slice(1,None) if di else slice(None),
                   slice(1,None) if dj==1 else slice(None,-1) if dj==-1 else slice(None))
                difference=total[a]-total[b]
                slope_limit=limit*np.hypot(di,dj)
                drop=abs(difference)
                transfer=weight*(.20*np.maximum(drop-slope_limit,0.)+creep*np.minimum(drop,slope_limit))
                forward=np.where(difference>0,transfer,0.)
                backward=np.where(difference<0,transfer,0.)
                demand[a]+=forward
                demand[b]+=backward
                fluxes.append((a,b,forward,backward))
            # Each tag fraction is frozen until all pairs have been evaluated.
            fraction=self.cover/np.maximum(np.maximum(demand,loose),1e-300)
            for a,b,forward,backward in fluxes:
                amount=fraction[(slice(None),*a)]*forward-fraction[(slice(None),*b)]*backward
                self.cover[(slice(None),*a)]-=amount
                self.cover[(slice(None),*b)]+=amount
            np.maximum(self.cover,0.,out=self.cover)
        return self.height()

    def erode(self,t,i,j,ustar,window,fetch):
        """A column supplies only its exposed horizon; loose redeposits have priority."""
        layers=self.original[:,i,j];deposits=self.cover[:,i,j]
        top=np.argmax(layers>0.,axis=0);columns=np.arange(len(i))
        cap=deposits.sum(0)
        # Pomeroy & Gray (1990), eq. 11, no standing vegetation. Q/fetch sets
        # the gross supply; returning parcels supply the opposing deposition flux.
        def rate(ut,reference):
            # Distinguish a local bond-breaking threshold from the transport
            # speed scale for grains of the same snow type.
            scale=reference if self.fixed_transport_scale else ut
            return self.aero_efficiency*.68*1.2/9.81*scale*np.maximum(ustar**2-ut**2,0.)/np.maximum(ustar,1.e-8)*self.area/fetch
        cover_strength=self.thresholds[0] if self.deposit_factor is None else self.thresholds[0]*self.deposit_factor[i,j]
        cover_rate=rate(cover_strength,self.thresholds[0])
        take_cover=np.minimum(cap,cover_rate*window)
        lifted=deposits*(take_cover/np.maximum(cap,1.e-300))[None,:]
        self.cover[:,i,j]=np.maximum(0.,deposits-lifted)
        bare=take_cover>=cap
        self.cover[:,i[bare],j[bare]]=0.
        # A very thin deposit must not shield the native surface for a full time step.
        spent=np.divide(take_cover,cover_rate,out=np.zeros_like(cap),where=cover_rate>0)
        strength=self.thresholds[top]
        if self.threshold_factor is not None:strength=strength*self.threshold_factor[i,j]
        take_native=np.minimum(layers[top,columns],rate(strength,self.thresholds[top])*np.maximum(window-spent,0.))*bare
        native=take_native>0.
        if native.any():
            a,b,k=i[native],j[native],top[native]
            depth=np.arange(len(layers))[:,None]<k
            self.violation_kg=max(self.violation_kg,float((layers[:,native]*depth).sum(0).max()),
                                  float(self.cover[:,a,b].sum(0).max()))
            self.original[k,a,b]-=take_native[native]
            previous=self.first[k,a,b]
            self.first[k,a,b]=np.where(np.isnan(previous),t,previous)
            lifted[k,columns[native]]+=take_native[native]
        if not np.any(lifted):return None
        tag,n=np.nonzero(lifted>0.)
        return i[n],j[n],tag,lifted[tag,n]


def impact_return(grains, contact, h, bed, gx, gy, speed, options, rng):
    """Redirect incoming parcels at the surface. Mass, diameter and source tag are conserved."""
    hits = np.flatnonzero(contact)
    if not len(hits) or speed <= 0:
        return np.empty(0, dtype=int)

    xy = grains[hits, :2]
    velocity = grains[hits, 3:6]
    normal = np.column_stack((-bed.sample(gx, xy), -bed.sample(gy, xy), np.ones(len(hits))))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    normal_speed = np.einsum('ij,ij->i', velocity, normal)
    tangent = velocity - normal_speed[:, None] * normal
    tangent_speed = np.linalg.norm(tangent, axis=1)
    probability = options['return_probability'] * (-np.expm1(-tangent_speed / options['capture_speed_m_s']))
    selected = (rng.random(len(hits)) < probability) & (normal_speed < 0.) & (tangent_speed > 1.e-6)
    returned = hits[selected]
    if len(returned):
        angle = np.deg2rad(rng.uniform(*options['exit_angle_deg'], len(returned)))
        exit_speed = np.linalg.norm(velocity[selected], axis=1) * options['speed_retention']
        along_surface = np.cos(angle)[:, None] * tangent[selected] / tangent_speed[selected, None]
        direction = along_surface + np.sin(angle)[:, None] * normal[selected]
        grains[returned, 3:6] = exit_speed[:, None] * direction
        grains[returned, 2] = bed.sample(h, xy[selected]) + .5 * grains[returned, 9]
    return returned


def frame_schedule(wind,dt,fps):
    end=wind['shutdown_s']+wind['fall_s']+wind['settle_s']
    # Show first grains at real speed, sustained erosion in time lapse, then wind-down.
    early=min(2.25,wind['shutdown_s'])
    times=np.unique(np.r_[np.arange(0,early,1/fps),np.arange(early,wind['shutdown_s'],wind['time_lapse']/fps),
                         np.arange(wind['shutdown_s'],end,2/fps),end])
    return np.unique(np.rint(times/dt).astype(int))


def simulate(solid,cfg,out,detail=None,diagnostics=False):
    from time import perf_counter
    if diagnostics: step_wall=[]; observation_wall=[]
    out.mkdir(parents=True,exist_ok=True);bed=Bed(solid,cfg)
    wind,par,clock=cfg['wind'],cfg['bed'],cfg['time']
    from wind_boundary import mass_by_origin
    boundary=None
    if 'boundary' in cfg:
        from wind_boundary import TunnelBoundary
        boundary=TunnelBoundary(bed,cfg)
    track_inlet = boundary is not None and boundary.rate > 0.
    in_flight_inlet = np.empty(0) if track_inlet else None
    dt=clock['step_s'];rng=np.random.default_rng(clock['seed']);period=clock['source_period_steps']
    if min(np.diff(par['layer_edges_m']))<=0 or not 0<=par['fine_fraction']<=1:raise ValueError('Invalid bed layers or fine fraction')
    phases=rng.integers(period,size=bed.shape)
    batches=[np.where(phases==n) for n in range(period)]
    frame_steps=frame_schedule(wind,dt,clock['fps']);save=set(frame_steps)
    # xyz, velocity, correlated turbulent slip, diameter, effective loading, packet mass, source layer
    grains=np.empty((0,13));nlayer=len(bed.original)
    exported=np.zeros((3,nlayer));landed=np.zeros(nlayer);gross=np.zeros(nlayer)
    history={key:[] for key in ('time','wind','original','cover','air','exported','landed','gross','height','native_profile','cover_profile')}
    ref=wind['reference_height_m'];rough=wind['roughness_m'];kf=wind.get('friction_ratio',.4/np.log1p(ref/rough))
    h=bed.height()
    from grain_material import load_material
    snow_material = load_material()
    proxy = snow_material['settling']
    fine_loading = projected_loading(proxy['diameter_m'], proxy['fall_speed_m_s'])
    lo=np.array([par['x_limits_m'][0],par['y_limits_m'][0]])
    hi=np.array([par['x_limits_m'][1],par['y_limits_m'][1]])
    lab=cfg.get('flat_benchmark')
    shear_profile=None
    advection_profile=None
    if lab and 'measured_speed_m_s' in lab:
        xp=np.asarray(lab['measured_x_m'])
        vp=np.asarray(lab['measured_speed_m_s'])
        if xp.shape!=vp.shape or len(vp)<2 or min(vp)<=0 or min(np.diff(xp))<=0:
            raise ValueError('Invalid measured wind transect')
        # Independent 3 cm anemometer transect; retain the downstream friction
        # reference when testing its shape. Do not apply the tunnel curve to a pile.
        observed=np.interp(bed.x,xp,vp)
        if lab.get('wind_probe_mode')=='advection':
            reference=kf*wind['speed_m_s']/.4*np.log1p(.03/rough)
            advection_profile=observed/reference
        else:shear_profile=observed[:,None]/vp[-1]
    flux_heights=np.arange(0,.2025,.0025)
    outlet_profile=np.zeros(len(flux_heights))  # last bin includes overflow
    outlet_history=[]
    if boundary:
        seeded_history=[];seed_bed_history=[]
        aperture_y=np.zeros(len(bed.y));aperture_y_history=[]
        cross_rolling=np.zeros((len(bed.x),len(bed.y)-1));cross_history=[]
    dmin,dmax = snow_material['fine_range_m']
    mid=len(bed.y)//2
    adjust_cover=bed.relax_simultaneous if par.get('simultaneous_slopes',False) else bed.relax_cover
    if 'coarse_median_um' in par:
        from scipy.special import ndtr,ndtri
        width=par['coarse_log_sigma']
        limits=ndtr(np.log(np.asarray(par['coarse_diameter_um'])/par['coarse_median_um'])/width)
    footprint=par.get('landing_spread_cells')
    pending=np.zeros_like(bed.cover)
    next_id=0
    ids=np.empty(0,dtype=np.int64)
    birth_step=np.empty(0,dtype=np.int32)
    flight_ids=cfg.get('display',{}).get('resolved_grains',False)
    impact=cfg.get('impact_return')
    if impact:
        amin,amax=impact['exit_angle_deg']
        if not (0<=impact['return_probability']<=1 and 0<impact['speed_retention']<=1 and
                0<amin<=amax<90 and impact['capture_speed_m_s']>0):
            raise ValueError('Invalid impact-return parameters')
    contact_rng=np.random.default_rng(clock['seed']+58921)
    audit=cfg.get('audit_exchange',{}).get('enabled',False)
    nx=len(bed.x)
    picked_x=np.zeros(nx);stuck_x=np.zeros(nx);returned_x=np.zeros(nx)
    exchanges=[]
    contact_audit=cfg.get('contacts',{}).get('audit',False)
    # Event counts, contact/return mass, and mass-weighted end-of-step delay and penetration.
    contact_totals=np.zeros(6)
    contact_history=[]
    flight=None
    if cfg.get('contacts',{}).get('mode','endpoint')!='endpoint':
        from wind_contact import ContactFlight
        flight=ContactFlight(cfg,bed)
        if flight.sensor_mass_y is not None:
            history['station_aperture_y_kg']=[]
    track_ids=flight_ids or flight is not None
    hit_counts=np.empty(0,dtype=np.int32)
    splash_on=flight is not None and flight.splash is not None
    parent_ids=np.empty(0,dtype=np.int64)
    splash_history=[]
    splash_outlet=np.zeros((2,len(flux_heights)))
    splash_outlet_history=[]
    budget = cfg.get('along_bed', {})
    resolved_budget = budget.get('audit',False)
    rolling = budget.get('mobility',0.) > 0.
    runout = budget.get('trapping_diameters',0.) > 0.
    if resolved_budget and not (audit and splash_on):
        raise ValueError('Spatial source accounting requires exchange and splash tracking')
    if resolved_budget:
        from scipy.ndimage import gaussian_filter1d
    if rolling or runout:
        from wind_surface_transport import surface_transfer, splash_runout
        if not resolved_budget or budget['rolling_friction'] <= 0:
            raise ValueError('Surface transport requires a positive friction and spatial accounting')
    if not 0 <= budget.get('threshold_variability',1.) <= 1 or min(budget.get('trapping_diameters',0.),budget.get('mobility',0.)) < 0:
        raise ValueError('Invalid rolling mobility, trapping length or threshold variability')
    if rolling and min(budget['adjustment_length_m'], budget['active_depth_m']) <= 0:
        raise ValueError('Surface transport lengths must be positive')
    probe_gain = 1.
    source_weight = budget.get('airborne_probe_fraction',0.)
    if not 0 <= source_weight <= 1:
        raise ValueError('Probe blending fraction must lie between 0 and 1')
    if (source_weight or rolling) and wind['speed_m_s'] > 0 and lab and 'surface_wind_x_m' in lab:
        locations, speeds = np.asarray(lab['surface_wind_x_m']), np.asarray(lab['surface_wind_m_s'])
        if len(locations) < 2 or locations.shape != speeds.shape or not np.all(np.diff(locations)>0) or not np.all(speeds>0):
            raise ValueError('Invalid surface wind observations')
        probe = np.interp(bed.x, locations, speeds)
        log_reference = kf*wind['speed_m_s']/.4*np.log1p(.03/rough)
        probe_gain = (probe/log_reference)[:,None]
    aero_probe_gain = 1. + source_weight*(probe_gain-1.)
    resistance = budget.get('rolling_resistance',0.)
    if resistance < 0 or not 0 < budget.get('mobile_fraction',1.) <= 1:
        raise ValueError('Invalid rolling resistance or active fraction')
    rolling_stress = np.zeros(bed.shape) if resistance else None
    aero_x = np.zeros(nx); secondary_pending = np.zeros(nx); secondary_settled = np.zeros(nx)
    slope_x = np.zeros(nx)
    slope_history = []
    rolling_faces = np.zeros(nx); rolling_out = np.zeros(nlayer); runout_out = np.zeros(nlayer)
    mechanism_history = []
    surface_export_history = []
    track_paths = budget.get('track_capture_paths',False)
    if track_paths and not resolved_budget:
        raise ValueError('Capture path tracking needs particle provenance')
    if track_paths:
        origin_x = np.empty(0)
        path_bin_width = budget.get('path_bin_width_m',.5)
        if path_bin_width <= 0:raise ValueError('Invalid launch-to-capture bin width')
        path_bins = int(np.ceil((hi[0]-lo[0])/path_bin_width))
        transfers = np.zeros((2,path_bins,path_bins))
        travel = np.zeros((2,4))  # landed mass, mass times dx, mass times |dx|, mass within 0.5 m
        transfer_history = []
        travel_history = []
    def flush_landings():
        if footprint and pending.any():
            # Each Lagrangian packet represents many grains with unresolved landing scatter.
            # Reflecting kernels preserve the landed mass of every depth tag at the audit boundary.
            deposited=gaussian_filter(pending,(0,*footprint),mode='reflect')
            bed.cover[:]+=deposited
            if audit:stuck_x[:]+=deposited.sum((0,2))
            pending.fill(0.)
            if resolved_budget:
                secondary_settled[:] += gaussian_filter1d(secondary_pending,footprint[0],mode='reflect') if footprint[0]>0 else secondary_pending
                secondary_pending.fill(0.)
    def write_cloud(folder,frame):
        np.savez_compressed(folder/f'cloud_{frame:04d}.npz',xyz=grains[:,:3].astype('f'),
                            diameter=grains[:,9].astype('f'),loading=grains[:,10].astype('f'),mass=grains[:,11],
                            **({'parent_id':parent_ids} if splash_on else {}),
                            **({'id':ids,'velocity':grains[:,3:6].astype('f'),'age':((step-birth_step)*dt).astype('f')} if flight_ids else {}))

    if detail is not None:
        if not flight_ids:raise ValueError('Detail capture requires parcel identifiers')
        start,end=detail
        if not 0<=start<end<=dt*frame_steps[-1]:raise ValueError('Detail times outside run')
        detail_steps=np.arange(round(start/dt),round(end/dt)+1)
        detail_heights=[]
        last_step=detail_steps[-1]
    else:last_step=frame_steps[-1]
    for step in range(last_step+1):
        if diagnostics: start_wall=perf_counter()
        t=step*dt;speed=wind_speed(t,wind);u0=kf*speed
        if step%clock['flow_update_steps']==0:
            flush_landings()
            if rolling and step:
                # Apply the stress in the preceding flow interval, not future wind.
                mean_speed = wind_speed(t-.5*clock['flow_update_steps']*dt,wind)
                surface_shear = kf*mean_speed*erosion_gain*probe_gain
                direction=(boundary.bed_direction(bed,surface_shear,mean_speed,rough)
                           if boundary and boundary.strength else None)
                faces, left = surface_transfer(bed,surface_shear,gx,
                                               clock['flow_update_steps']*dt,budget,t,direction,cross_rolling if direction is not None else None)
                rolling_faces += faces.sum(1)
                if resistance:
                    # Shear used to maintain the moving surface mass q/v.
                    flux = faces/(clock['flow_update_steps']*dt*bed.dx)
                    rolling_stress = resistance*9.81*flux/np.maximum(surface_shear,.05)
                rolling_out += left
                exported[0] += left
                outlet_profile[0] += left.sum()
            creep=min(.18,par.get('creep_m2_s',0.)*dt*clock['flow_update_steps']/bed.dx**2)
            if resolved_budget:cover_before = bed.cover.sum(axis=(0,2))
            h=adjust_cover(par['repose_deg'],creep*(speed/wind['speed_m_s'] if wind['speed_m_s'] else 0.))
            if resolved_budget:slope_x += bed.cover.sum(axis=(0,2))-cover_before
            if lab:
                # Homogeneous strip of the lab's metre-wide bed. Mirror the banks to
                # avoid treating the sides as exposed edges of an isolated mound.
                mirror=np.concatenate((h,h[:,::-1]),axis=1)-lab['initial_depth_m']
                gain,side,gx,gy=[f[:,:h.shape[1]] for f in topo_response(mirror,bed.dx,periodic_y=True)]
            else:gain,side,gx,gy=topo_response(h,bed.dx)
            erosion_gain=gain
            if 'crest_shear' in par:
                crest=np.maximum(h-gaussian_filter(h,par['crest_width_cells']),0.)/bed.dx
                erosion_gain=np.minimum(1.65,gain+par['crest_shear']*crest)
            if shear_profile is not None:
                erosion_gain=erosion_gain*shear_profile
                gain=gain*shear_profile
            source_gain = erosion_gain*aero_probe_gain if source_weight else erosion_gain
            if flight:
                wind_fields=(gain,side,gx,gy)
                if advection_profile is not None:
                    wind_fields+= (np.broadcast_to(advection_profile[:,None],gain.shape),)
                wind_fields=np.stack(wind_fields)
        if step:
            if len(grains):
                if flight:
                    outcomes,exit_z=flight.advance(grains,ids,hit_counts,rng.normal(size=(len(grains),3)),h,
                                                   wind_fields,speed,u0,returned_x,contact_totals)
                    if splash_on:
                        # Process the residual flight time of every new cohort within this outer step.
                        # The source cell is debited before the next cohort can withdraw material.
                        batches_splash=[]
                        if track_paths:child_origins=[]
                        newborn=flight.eject(bed,h,t,gross,picked_x,include_inlet=True)
                        while newborn is not None:
                            child,remaining,parents,child_inlet=newborn
                            child_ids=np.arange(next_id,next_id+len(child),dtype=np.int64)
                            next_id+=len(child)
                            visits=np.zeros(len(child),dtype=np.int32)
                            if track_paths:child_origins.append(child[:,0].copy())
                            result,zout=flight.advance(child,child_ids,visits,rng.normal(size=(len(child),3)),
                                                      h,wind_fields,speed,u0,returned_x,contact_totals,remaining)
                            batches_splash.append((child,child_ids,visits,parents,result,zout,child_inlet))
                            newborn=flight.eject(bed,h,t,gross,picked_x,include_inlet=True)
                        if batches_splash:
                            children,new_ids,visits,parents,result,zout,shares=zip(*batches_splash)
                            if track_inlet:in_flight_inlet=np.concatenate((in_flight_inlet,*shares))
                            grains=np.concatenate((grains,*children))
                            if track_paths:origin_x=np.concatenate((origin_x,*child_origins))
                            ids=np.concatenate((ids,*new_ids))
                            hit_counts=np.concatenate((hit_counts,*visits))
                            parent_ids=np.concatenate((parent_ids,*parents))
                            birth_step=np.r_[birth_step,np.full(len(grains)-len(birth_step),step,dtype=np.int32)]
                            outcomes=np.concatenate((outcomes,*result))
                            exit_z=np.concatenate((exit_z,*zout))
                    settle=outcomes==1
                    outlet=outcomes==2
                    side_exit=outcomes==3
                    ceiling=outcomes==4
                    gone=outcomes>=2
                    if outlet.any():
                        bins=np.clip(np.searchsorted(flux_heights,exit_z[outlet],side='right')-1,0,len(flux_heights)-1)
                        outlet_profile+=np.bincount(bins,grains[outlet,11],minlength=len(flux_heights))
                        if boundary:
                            aperture_y += boundary.aperture_mass(grains[outlet,1], exit_z[outlet], grains[outlet,11], bed)
                        if splash_on:
                            for origin in (0,1):
                                which=(parent_ids[outlet]>=0)==origin
                                splash_outlet[origin]+=np.bincount(bins[which],grains[outlet,11][which],minlength=len(flux_heights))
                else:
                    xy=grains[:,:2];z=np.maximum(grains[:,2]-bed.sample(h,xy),0.)
                    shear=u0*bed.sample(gain,xy)
                    log_speed=shear/.4*np.log1p(np.maximum(z,.0002)/rough)
                    if advection_profile is not None:
                        log_speed*=np.interp(xy[:,0],bed.x,advection_profile)
                    log_speed=np.minimum(log_speed,1.55*speed)
                    lateral=bed.sample(side,xy)*log_speed
                    updraft = 0.
                    if boundary and boundary.strength:
                        span, updraft = boundary.cross_velocity(xy[:,1], z, speed)
                        lateral += span
                    vertical=(log_speed*bed.sample(gx,xy)+lateral*bed.sample(gy,xy))*np.exp(-z/.075) + updraft
                    flow=np.column_stack((log_speed,lateral,vertical))
                    memory=.055
                    decay=np.exp(-dt/memory)
                    grains[:,6:9]=decay*grains[:,6:9]+np.sqrt(1-decay**2)*rng.normal(size=(len(grains),3))*shear[:,None]*[1.4,.80,.70]
                    if contact_audit:
                        start_clearance=z.copy()
                    grains[:,3:6]=grain_step(grains[:,3:6],flow+grains[:,6:9],grains[:,9],dt,grains[:,10])
                    grains[:,:3]+=dt*grains[:,3:6]
                    if lab:
                        # Reflection represents symmetry of the interior strip, not loss
                        # of snow at a fictitious side outlet.
                        width_y=hi[1]-lo[1]
                        phase=(grains[:,1]-lo[1])%(2*width_y)
                        flipped=phase>=width_y
                        grains[:,1]=lo[1]+np.where(flipped,2*width_y-phase,phase)
                        grains[flipped,4]*=-1
                        grains[flipped,7]*=-1
                    outlet=grains[:,0]>=hi[0]
                    if outlet.any():
                        cross=grains[outlet]
                        lag=(cross[:,0]-hi[0])/np.maximum(cross[:,3],1.e-12)
                        cross_xy=cross[:,:2]-lag[:,None]*cross[:,3:5]
                        above=cross[:,2]-lag*cross[:,5]-bed.sample(h,cross_xy)
                        bins=np.clip(np.searchsorted(flux_heights,above,side='right')-1,0,len(flux_heights)-1)
                        outlet_profile+=np.bincount(bins,cross[:,11],minlength=len(flux_heights))
                        if boundary:
                            aperture_y += boundary.aperture_mass(cross_xy[:,1], above, cross[:,11], bed)
                    side_exit=(np.any(grains[:,:2]<lo,axis=1)|(grains[:,1]>=hi[1]))&~outlet
                    ceiling=(grains[:,2]>=par['roof_m'])&~(outlet|side_exit)
                    gone=outlet|side_exit|ceiling
                    clearance=grains[:,2]-bed.sample(h,grains[:,:2])
                    settle=(clearance<=0)&~gone
                    if contact_audit and settle.any():
                        mass=grains[settle,11]
                        depth=np.maximum(-clearance[settle],0.)
                        late_fraction=depth/np.maximum(start_clearance[settle]+depth,1.e-15)
                        contact_totals[:2]+=[len(mass),mass.sum()]
                        contact_totals[4:]+=[mass @ (dt*late_fraction),mass @ depth]
                    if impact and impact['return_probability']>0:
                        returned=impact_return(grains,settle,h,bed,gx,gy,speed,impact,contact_rng)
                        settle[returned]=False
                        if contact_audit:
                            contact_totals[2:4]+=[len(returned),grains[returned,11].sum()]
                        if audit and len(returned):
                            ix=np.clip(np.floor((grains[returned,0]-lo[0])/bed.dx).astype(int),0,nx-1)
                            returned_x+=np.bincount(ix,weights=grains[returned,11],minlength=nx)
                tags=grains[:,12].astype(int);m=grains[:,11]
                for row,mask in enumerate((outlet,side_exit,ceiling)):
                    exported[row]+=mass_by_origin(tags[mask],m[mask],nlayer,in_flight_inlet[mask] if track_inlet else None)
                if settle.any():
                    if runout:
                        movers = np.flatnonzero(settle & (parent_ids>=0))
                        if len(movers):
                            xy = splash_runout(grains[movers],bed,gx,gy,budget)
                            if lab:
                                phase=(xy[:,1]-lo[1])%(2*(hi[1]-lo[1]))
                                xy[:,1]=lo[1]+np.minimum(phase,2*(hi[1]-lo[1])-phase)
                            # Resolve the earliest boundary along the straight rolling segment.
                            start=grains[movers,:2]
                            downstream=xy[:,0]>=hi[0]
                            other=(xy[:,0]<lo[0])|(xy[:,1]<lo[1])|(xy[:,1]>hi[1])
                            both=np.flatnonzero(downstream&other)
                            if len(both):
                                y_edge=np.where(xy[both,1]<lo[1],lo[1],hi[1])
                                downstream[both]=((hi[0]-start[both,0])/(xy[both,0]-start[both,0]) <=
                                                  (y_edge-start[both,1])/(xy[both,1]-start[both,1]))
                            leaving=downstream|other
                            for row,pick in ((0,downstream),(1,other & ~downstream)):
                                which=movers[pick]
                                escaped=mass_by_origin(tags[which],m[which],nlayer,in_flight_inlet[which] if track_inlet else None)
                                exported[row]+=escaped
                                if row==0:
                                    runout_out+=escaped
                                    outlet_profile[0]+=escaped.sum()
                                    splash_outlet[1,0]+=escaped.sum()
                            grains[movers,:2]=xy
                            settle[movers[leaving]]=False
                            gone[movers[leaving]]=True
                    if track_paths:
                        start_x=origin_x[settle];stop_x=grains[settle,0]
                        src=np.clip(((start_x-lo[0])/path_bin_width).astype(int),0,path_bins-1)
                        dest=np.clip(((stop_x-lo[0])/path_bin_width).astype(int),0,path_bins-1)
                        kind=(parent_ids[settle]>=0).astype(int)
                        mass_settle=m[settle];displacement=stop_x-start_x
                        np.add.at(transfers,(kind,src,dest),mass_settle)
                        for k,weight in enumerate((mass_settle,mass_settle*displacement,mass_settle*abs(displacement),
                                                   mass_settle*(abs(displacement)<.5))):
                            travel[:,k]+=np.bincount(kind,weight,minlength=2)
                    destination = pending if footprint else bed.cover
                    mass_settled = m[settle]
                    if track_inlet:
                        inlet_settled = in_flight_inlet[settle]
                    loc=(grains[settle,:2]-bed.origin)/bed.dx
                    lower=np.floor(loc).astype(int);frac=loc-lower
                    for di,dj in ((0,0),(1,0),(0,1),(1,1)):
                        a,b=np.clip(lower+[di,dj],0,np.array(bed.shape)-1).T
                        fraction=np.prod(np.where([di,dj],frac,1-frac),axis=1)
                        weights=fraction*mass_settled
                        if track_inlet:
                            np.add.at(destination,(tags[settle],a,b),fraction*(mass_settled-inlet_settled))
                            np.add.at(destination[-1],(a,b),fraction*inlet_settled)
                        else:
                            np.add.at(destination,(tags[settle],a,b),weights)
                        if resolved_budget:
                            secondary = parent_ids[settle]>=0
                            dest = secondary_pending if footprint else secondary_settled
                            dest += np.bincount(a[secondary],weights=weights[secondary],minlength=nx)
                        if not footprint:
                            np.add.at(h,(a,b),weights/(bed.area*bed.rho))
                            if audit:stuck_x+=np.bincount(a,weights=weights,minlength=nx)
                    landed+=mass_by_origin(tags[settle],mass_settled,nlayer,inlet_settled if track_inlet else None)
                if track_paths:origin_x=origin_x[~(gone|settle)]
                grains=grains[~(gone|settle)]
                if track_inlet:in_flight_inlet=in_flight_inlet[~(gone|settle)]
                if splash_on:parent_ids=parent_ids[~(gone|settle)]
                if flight:hit_counts=hit_counts[~(gone|settle)]
                if track_ids:
                    ids=ids[~(gone|settle)]
                    birth_step=birth_step[~(gone|settle)]
            ii,jj=batches[step%period]
            source_shear = u0*source_gain[ii,jj]
            if resistance:
                source_shear = np.sqrt(np.maximum(source_shear**2-rolling_stress[ii,jj]/1.2,0.))
            release=bed.erode(t,ii,jj,source_shear,dt*period,par['fetch_m'])
            if release is not None:
                i,j,tag,m=release
                if audit:picked_x+=np.bincount(i,weights=m,minlength=nx)
                if resolved_budget:aero_x+=np.bincount(i,weights=m,minlength=nx)
                gross+=np.bincount(tag,m,minlength=nlayer)
                if track_inlet:
                    i,j,tag,m,new_inlet=boundary.joint_takeoff(release,len(bed.y))
                    in_flight_inlet=np.concatenate((in_flight_inlet,new_inlet))
                # One mass parcel represents a population. Diameter is sampled by mass fraction.
                xy=bed.xy[i,j]+rng.uniform(-.28,.28,(len(i),2))*bed.dx
                z=bed.sample(h,xy)
                fine=rng.random(len(m))<par['fine_fraction']
                fines_d=np.exp(rng.uniform(np.log(dmin),np.log(dmax),len(m)))
                if 'coarse_median_um' in par:
                    coarse_d=par['coarse_median_um']*np.exp(width*ndtri(rng.uniform(*limits,len(m))))
                else:coarse_d=rng.uniform(*par['coarse_diameter_um'],len(m))
                d=np.where(fine,fines_d,coarse_d*1e-6)
                shear=u0*gain[i,j]
                vx=shear*rng.uniform(.9,2.0,len(i));vy=rng.normal(0,.22,len(i))*shear
                vz=vx*gx[i,j]+vy*gy[i,j]+shear*rng.uniform(.65,1.7,len(i))
                new=np.column_stack((xy,z,vx,vy,vz,np.zeros((len(i),3)),d,np.where(fine,fine_loading,917.),m,tag))
                if track_paths:origin_x=np.r_[origin_x,xy[:,0]]
                if splash_on:parent_ids=np.r_[parent_ids,np.full(len(new),-1,dtype=np.int64)]
                if flight:hit_counts=np.r_[hit_counts,np.zeros(len(new),dtype=np.int32)]
                if track_ids:
                    ids=np.r_[ids,np.arange(next_id,next_id+len(new),dtype=np.int64)]
                    birth_step=np.r_[birth_step,np.full(len(new),step,dtype=np.int32)]
                    next_id+=len(new)
                grains=np.concatenate((grains,new))
                np.add.at(h,(i,j),-m/(bed.area*bed.rho))
            if boundary:
                incoming=boundary.inlet(step,t,bed,cfg,h,kf,fine_loading,(dmin,dmax))
                if incoming is not None:
                    count=len(incoming)
                    in_flight_inlet=np.concatenate((in_flight_inlet,incoming[:,11]))
                    grains=np.concatenate((grains,incoming))
                    if track_paths:origin_x=np.r_[origin_x,incoming[:,0]]
                    if splash_on:parent_ids=np.r_[parent_ids,np.full(count,-1,dtype=np.int64)]
                    if flight:hit_counts=np.r_[hit_counts,np.zeros(count,dtype=np.int32)]
                    if track_ids:
                        ids=np.r_[ids,np.arange(next_id,next_id+count,dtype=np.int64)]
                        birth_step=np.r_[birth_step,np.full(count,step,dtype=np.int32)]
                        next_id+=count
        if diagnostics:
            export_start=perf_counter()
            step_wall.append(export_start-start_wall)
        if step in save:
            if flight and flight.sensor_mass_y is not None:
                history['station_aperture_y_kg'].append(flight.sensor_mass_y.copy())
            flush_landings()
            h=bed.height()
            air=mass_by_origin(grains[:,12].astype(int),grains[:,11],nlayer,in_flight_inlet)
            original=bed.original.sum((1,2));cover=bed.cover.sum((1,2))
            available=bed.initial_mass.copy()
            if boundary:
                if boundary.rate:available[boundary.tag]+=boundary.input
                seeded_history.append(boundary.input)
                aperture_y_history.append(aperture_y.copy())
                if step==round(wind['shutdown_s']/dt) or step==last_step or step==0:
                    seed_bed_history.append((bed.cover[-1] if boundary.rate else np.zeros_like(h)).copy())
                    cross_history.append(cross_rolling.copy())
            np.testing.assert_allclose(original+cover+air+exported.sum(0),available,rtol=0,atol=2e-10)
            if bed.violation_kg!=0:raise ArithmeticError('A covered native layer was eroded')
            outlet_history.append(outlet_profile.copy())
            if splash_on:
                splash_history.append(flight.splash_stats.copy())
                splash_outlet_history.append(splash_outlet.copy())
            if contact_audit:contact_history.append(contact_totals.copy())
            if track_paths:
                transfer_history.append(transfers.copy())
                travel_history.append(travel.copy())
            if resolved_budget:
                mechanism_history.append(np.stack((aero_x,picked_x-aero_x,stuck_x-secondary_settled,secondary_settled,rolling_faces)))
                slope_history.append(slope_x.copy())
                surface_export_history.append(np.stack((rolling_out,runout_out)))
            if audit:exchanges.append(np.stack((picked_x,stuck_x,returned_x)))
            n=len(history['time'])
            if detail is None and cfg.get("display",{}).get("save_clouds",True):write_cloud(out,n)
            values=(t,speed,original,cover,air,exported.copy(),landed.copy(),gross.copy(),h.astype('f'),
                    (bed.original[:,:,mid]/(bed.rho*bed.area)).astype('f'),(bed.cover[:,:,mid].sum(0)/(bed.rho*bed.area)).astype('f'))
            for key,value in zip(history,values):history[key].append(value)
            if n%25==0:print(f'{t:6.1f}s | original {original.sum():.3f} kg | in flight {air.sum()*1000:.1f} g | out {exported.sum():.3f} kg',flush=True)
        if detail is not None and step>=detail_steps[0]:
            write_cloud(out,len(detail_heights))
            # Observe without flushing pending deposition or changing the solver's flow cache.
            detail_heights.append(bed.height().astype('f'))
        if diagnostics: observation_wall.append(perf_counter()-export_start)
    if detail is not None:
        np.savez_compressed(out/'wind.npz',height=detail_heights,time=dt*detail_steps,
                            x=bed.x,y=bed.y,config=json.dumps(cfg))
        return
    output_start=perf_counter()
    np.savez_compressed(out/'wind.npz',**history,**(dict(inlet_kg=seeded_history,inlet_bed_kg=seed_bed_history,rolling_cross_y_kg=cross_history,outlet_aperture_y_kg=aperture_y_history) if boundary else {}),**(dict(launch_to_capture_kg=transfer_history,capture_travel=travel_history) if track_paths else {}),**(dict(mechanism_x=mechanism_history,surface_exports=surface_export_history,slope_x=slope_history) if resolved_budget else {}),**(dict(splash_bins=splash_history,origin_flux=splash_outlet_history) if splash_on else {}),**({'contact_events':contact_history} if contact_audit else {}),**({'exchange_x':exchanges} if audit else {}),outlet_profile=outlet_history,outlet_z=flux_heights,x=bed.x,y=bed.y,rho=bed.rho,initial_mass=bed.initial_mass,
                        first=bed.first,buried_release_kg=bed.violation_kg,config=json.dumps(cfg))

    if diagnostics:
        np.savez(out/'step_timing_v1.npz',step_s=step_wall,observation_s=observation_wall,final_write_s=perf_counter()-output_start)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solid',type=Path);parser.add_argument('target',type=Path)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_suffix('.toml'))
    parser.add_argument('--detail',nargs=2,type=float,metavar=('START','END'),help='Only record the given interval at solver cadence')
    args=parser.parse_args()
    simulate(args.solid,tomllib.loads(args.config.read_text()),args.target,args.detail)
