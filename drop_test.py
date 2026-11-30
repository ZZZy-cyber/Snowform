"""Free falling rigid cube on a gravity-settled three-dimensional MPM snow pile."""
import argparse
import ctypes
import json
from pathlib import Path
import tomllib
import numpy as np
from avalanche import native_step

ROOT=Path(__file__).resolve().parent

def run(config,output,control=False,audit_volume=False,control_history=False):
    if control_history and not control:
        raise ValueError('A control history requires an unloaded run')
    with open(config,'rb') as file:settings=tomllib.load(file)
    if 'material_file' in settings:
        with (Path(config).parent/settings['material_file']).open('rb') as handle:
            material_settings=tomllib.load(handle)
        for section,values in material_settings.items():
            scene=settings.setdefault(section,{})
            if scene.keys() & values.keys():
                raise ValueError(f'Scene overrides frozen material properties in {section}')
            scene.update(values)
    snow=settings['pile'];box=settings['cube'];sim=settings['numerics']
    dx=sim['dx_m'];fps=sim['fps'];g=sim['gravity']
    if min(dx,fps,g,sim['seconds'],box['mass_kg'],box['edge_m'],snow['radius_m'],snow['height_m'],snow['density_kg_m3'])<=0 or box['clearance_m']<0:
        raise ValueError('Invalid pile, impactor or numerical dimensions')
    radius=snow['radius_m'];peak=snow['height_m'];spacing=sim.get('point_spacing_m', .54*dx)
    if not 0 < spacing <= dx:
        raise ValueError('The material-point spacing must be positive and at most one grid cell')
    xy=np.arange(-radius,radius+spacing,spacing);z=np.arange(.5*spacing,peak+spacing,spacing)
    x=np.stack(np.meshgrid(xy,xy,z,indexing='ij'),-1).reshape(-1,3)
    rng=np.random.default_rng(sim['seed'])
    x+=rng.uniform(-.27,.27,x.shape)*spacing
    angle=np.arctan2(x[:,1],x[:,0])
    r=np.hypot(x[:,0],x[:,1])/(radius*(1+.035*np.sin(3*angle+.4)+.025*np.cos(5*angle)))
    height = peak if snow.get('flat_sample', False) else peak*np.maximum(0.,1-r**1.45)**1.18
    x=np.ascontiguousarray(x[x[:,2]<=height])
    n=len(x); v=np.zeros_like(x);F=np.tile(np.eye(3),(n,1,1));T=np.zeros_like(F);C=np.zeros_like(F)
    J=np.ones(n);volume=np.full(n,spacing**3);mass=snow['density_kg_m3']*volume
    crushing='pore_collapse' in settings
    # Optional density scaling normalised to the snow used in the laboratory fit.
    young=snow['young_pa']
    if 'initial_stiffness' in settings:
        fit=settings['initial_stiffness']
        if fit['reference_density_kg_m3']<=0 or fit['density_exponent']<=0:
            raise ValueError('Reference density and exponent must be positive')
        young *= (snow['density_kg_m3']/fit['reference_density_kg_m3'])**fit['density_exponent']
    shared = [snow['density_kg_m3'],young,snow['poisson'],snow['cap_pa']]
    if not (snow['young_pa'] > 0 and 0 <= snow['poisson'] < .5 and snow['cap_pa'] > 0):
        raise ValueError('Invalid elastic modulus, Poisson ratio or initial crush pressure')
    if crushing:
        # Unused Cam-Clay fields in the shared native material layout.
        material = np.tile(shared + [0., 1., 1., 0.], (2, 1))
        params = settings['pore_collapse']
        values=[params[k] for k in ('locking_density_kg_m3','hardening_ratio','tensile_strength_pa')]
        material_mode=0
        if 'residual_ratio' in params or 'softening_log_strain' in params:
            values.extend([params['residual_ratio'],params['softening_log_strain']])
            material_mode=4
        dense_keys=('dense_tensile_gain_pa','dense_modulus_gain','network_onset_kg_m3')
        if any(k in params for k in dense_keys):
            if not (material_mode & 4):
                values.extend([1.,.1])
            values.extend(params[k] for k in dense_keys)
            material_mode |= 8
        if 'particle_contact_half_extent' in sim:
            if not material_mode & 8 or not 0 <= sim['particle_contact_half_extent'] <= .5:
                raise ValueError('Subcell contact needs a dense-network material and a particle half extent between 0 and 0.5')
            values.append(sim['particle_contact_half_extent'])
            material_mode |= 16
        if params.get('volumetric_cap',False):
            material_mode |= 32
        if 'relaxation_s' in params:
            if not material_mode & 16:
                raise ValueError('Pressure relaxation requires the particle contact model')
            values.extend([params['relaxation_s'],params['relaxed_cap_fraction']])
            material_mode |= 64
        if 'lateral_shear' in settings:
            shear=settings['lateral_shear'];bed=settings['bed']
            if not material_mode & 64 or bed['friction']<0:
                raise ValueError('Lateral shear needs the calibrated pressure-relaxation material and a frictional bed')
            values.extend([shear['critical_slope'],shear['cohesion_pa'],bed['roughness_traction_pa']])
            material_mode |= 128
        crush_spec=np.array(values,dtype=float)
        h = np.zeros(n)
    else:
        material = np.tile(shared + [snow[k] for k in ('cohesion_ratio','critical_state_slope','hardening')] + [0.], (2, 1))
        bulk = young/(3*(1-2*snow['poisson']))
        h = np.full(n, -np.arcsinh(snow['cap_pa']/bulk)/snow['hardening'])
    lost=np.zeros(n,'B');layer=np.zeros(n,'B')
    origin=np.array([-radius-.32,-radius-.32,-4*dx])
    shape=np.ceil((np.array([radius+.32,radius+.32,peak+.32])-origin)/dx).astype('i')+1
    floor=np.zeros(tuple(shape[:2]));normal=np.zeros((*floor.shape,3));normal[:,:,2]=1.
    if audit_volume and not crushing:
        raise ValueError('Volume audit requires porous snow')
    audit=np.zeros((n,11)) if audit_volume else None
    if audit_volume:
        # Entries 0:9 transport the total F independently of scalar J. The two
        # remaining columns accumulate the path length and largest position projection.
        audit[:,:9]=np.eye(3).ravel()
    audit_args=(audit,) if audit_volume else ()
    audit_summary=[]
    basic=native_step();coupled=native_step(impact=True,pore_crush=crushing,audit_geometry=audit_volume)
    state=np.zeros(16);state[6]=1.
    if box.get('shape', 'cube') not in ('cube','guided_cylinder','guided_slider'):
        raise ValueError('Unsupported drop body shape')
    cylinder = box.get('shape', 'cube') == 'guided_cylinder'
    slider=box.get('shape')=='guided_slider'
    if slider and (not crushing or box['centre_height_m']<box['edge_m']/2 or box['initial_speed_m_s']<=0):
        raise ValueError('Horizontal slide requires porous snow, positive speed and floor clearance')
    if cylinder and not crushing:
        raise ValueError('The reference punch requires the porous material')
    spec = np.array([box['edge_m'],box['mass_kg'],box['friction']] + ([box['height_m']] if cylinder else []))
    bed_mu=settings.get("bed",{}).get("friction",.64)
    def step(dt,gravity,drop=False):
        count=ctypes.c_int()
        args=(n,x,v,F,T,C,J,h,lost,layer,mass,volume,material,origin,shape,floor,normal,
              dx,.0007,dt,.32,gravity,bed_mu,bed_mu,0.,1.,ctypes.byref(count))
        if crushing:
            body_mode=(3 if slider else 2 if cylinder else 1) if drop else 0
            err=coupled(*args,state,spec,crush_spec,body_mode | material_mode,*audit_args)
        else: err=coupled(*args,state,spec) if drop else basic(*args)
        if err:raise RuntimeError(err.decode())
    # Establish self weight before measuring the drop. Damping is restricted to preparation.
    for i in range(20):
        step(.014,g*min(1,(i+1)/9))
        v*=.76;C*=.76
    preload_speed=float(np.sqrt(np.mean(np.sum(v*v,axis=1))))
    h0=h.copy();horizontal=np.max(np.abs(x[:,:2]),axis=1)
    surface=float(x[horizontal<box['edge_m']/2,2].max()+spacing*.38)
    if snow.get('flat_sample', False):
        # The lab datum is the plane of the initially level sample.
        surface = peak
    state[2]=surface+box['clearance_m']+box.get('height_m', box['edge_m'])/2
    if slider:
        state[0]=-radius-box['edge_m']/2-box['clearance_m']
        state[2]=box['centre_height_m']
        state[3]=box['initial_speed_m_s']
    N=round(sim['seconds']*fps)+1
    pos=[];volume_history=[];cube=[];plastic=[];pore_history=[]
    column_energy=[];velocities=[]
    if cylinder:
        shear=young/(2*(1+snow['poisson']))
        lame=young*snow['poisson']/((1+snow['poisson'])*(1-2*snow['poisson']))

    if crushing:
        initial_plastic_log_volume = np.log(J/np.linalg.det(F))
    for i in range(N):
        if i:step(1/fps,g,not control)
        if control and not control_history and i not in (0,N-1):continue
        pos.append(x.astype('f'));volume_history.append((J*volume).astype('f'));cube.append(state.copy())
        if slider:velocities.append(v.astype("f"))
        if audit_volume:
            det_total=np.linalg.det(audit[:,:9].reshape(n,3,3))
            audit_summary.append(float(np.max(np.abs(det_total/J-1))))
        if cylinder and not control:
            bottom=state[2]-box['height_m']/2
            inside=(np.hypot(x[:,0],x[:,1])<box['edge_m']/2)&(x[:,2]<=bottom)&(x[:,2]>=bottom-.04)
            log_stretch=np.log(np.linalg.svd(F[inside],compute_uv=False))
            w=shear*(log_stretch**2).sum(axis=1)+.5*lame*log_stretch.sum(axis=1)**2
            network=0.
            if 'network_onset_kg_m3' in params:
                compact_density=snow['density_kg_m3']*np.exp(log_stretch.sum(1))/J[inside]
                onset=params['network_onset_kg_m3']
                network=np.clip((compact_density-onset)/(params['locking_density_kg_m3']-onset),0.,1.)**2
            column_energy.append(float(np.dot(volume[inside],w*(1+params.get('dense_modulus_gain',0.)*network))))
        if not control:
            if crushing:
                pore_history.append((h-h0).astype('f'))
                plastic.append((np.log(J/np.linalg.det(F))-initial_plastic_log_volume).astype('f'))
            else:
                plastic.append((h-h0).astype('f'))
        if slider and i%15==0:
            print('frame',i,'slider x/vx',state[0],state[3],flush=True)
        elif i%15==0:print('frame',i,'block z/vz',state[2],state[5],'upward snow impulse',state[15],flush=True)
    audit_fields = {} if audit is None else {
        'det_F_vs_J_max_relative':audit_summary, 'projection_path_m':audit[:,9], 'max_projection_m':audit[:,10]}
    if control:
        np.savez_compressed(output,xyz=pos,volume=volume_history,mass=mass,elapsed_s=(N-1)/fps,
                            **(dict(time_s=np.arange(N)/fps) if control_history else {}),**audit_fields)
        return
    np.savez_compressed(output,xyz=pos,volume=volume_history,cube=cube,plastic_log_volume=plastic,
        **({'pore_collapse_log_strain':pore_history} if crushing else {}),
        **({'column_elastic_energy_J':column_energy} if cylinder else {}),
        **(dict(velocity=velocities) if slider else {}),
        **audit_fields, mass=mass,meta=json.dumps(dict(settings=settings,fps=fps,initial_young_pa=young,surface_z_m=surface,preload_speed_m_s=preload_speed,
        reference_spacing_m=spacing,model='principal_pore_crush_apic_slider' if slider else ('principal_pore_crush_apic_cylinder' if cylinder else 'principal_pore_crush_apic_cube') if crushing else 'cam_clay_apic_cube')))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--config',type=Path,default=ROOT/'drop_rebound.toml')
    p.add_argument('--control',action='store_true',help='Run with gravity and no impactor; save initial and final pile states')
    p.add_argument('--control-history',action='store_true',help='Save the unloaded pile at every output time')
    p.add_argument('--audit-volume',action='store_true',help='Integrate a separate total F and record residual contact projection distances')
    args=p.parse_args();run(args.config,args.output,args.control or args.control_history,args.audit_volume,args.control_history)
