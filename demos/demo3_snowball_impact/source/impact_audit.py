"""Independent checks on saved finite links, physical sizes, ballistic splice and fracture energetics."""
import argparse, json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from impact import D,cfg,configuration,flight
def audit(tier):
    cfg.update(configuration(tier))
    d=D/tier/'impact';a=dict(np.load(d/'initial.npz'));rows=json.loads((d/'frames.json').read_text());stats=json.loads((d/'stats.json').read_text())
    mass=a['mass'];edges=a['edges'];Einc=stats[0]['kinetic_J'];n=len(mass);tc=float(a['contact_time'])
    first=np.load(d/rows[0]['file']);last=np.load(d/'handoff.npz')
    initialNoContact=np.min(cKDTree(a['X']).query(a['X'],k=2)[0][:,1]-2*a['radius'])
    broken=np.zeros(len(edges),bool);max_pos=max_vel=max_pen=max_center=0.;groups=[];allfinite=True
    flight_table=[]
    inertia=.4*mass*a['radius']**2
    for row in rows:
        with np.load(d/row['file']) as f:
            c=f['component'];live=~f['broken'];allfinite&=all(np.isfinite(f[key]).all() for key in ['x','v','F','alpha','damage','volume'])
            assert not np.any(broken&live);broken=~live
            g=coo_matrix((np.ones(live.sum()),(edges[live,0],edges[live,1])),shape=(n,n))
            count,ind=connected_components(g,directed=False)
            assert len(np.unique(np.column_stack([ind,c]),axis=0))==len(np.unique(c))==count
            max_pen=max(max_pen,float(np.max(f['x'][:,0]+a['radius'])));max_center=max(max_center,float(f['x'][:,0].max()))
            if row['stage']=='flight':
                com=np.average(f['x'],weights=mass,axis=0);v=np.average(f['v'],weights=mass,axis=0);t=f['t'];G=np.array([0.,0.,-cfg['gravity']])
                max_pos=max(max_pos,np.linalg.norm(com-(a['start']+a['launch']*t+.5*G*t*t)));max_vel=max(max_vel,np.linalg.norm(v-(a['launch']+G*t)))
                pos,vel,spin=f['x'],f['v'],f['omega']
                pvec=mass@vel
                ang=mass@np.cross(pos-com,vel-v)+inertia@spin
                kinetic=.5*(mass@np.sum(vel**2,axis=1)+inertia@np.sum(spin**2,axis=1))
                grav_potential=cfg['gravity']*(mass@pos[:,2])
                flight_table.append([t,*com,*v,*pvec,*ang,kinetic,grav_potential,kinetic+grav_potential,float(f['damage'].max())])
                assert not broken.any() and np.max(f['damage'])==0 and count==1
            if row is rows[-1]:
                for lab in np.unique(c):
                    ix=np.flatnonzero(c==lab);m=mass[ix];p=f['x'][ix];center=np.average(p,axis=0,weights=m);cv=np.average(f['v'][ix],axis=0,weights=m)
                    if len(ix)>1:groups.append(dict(component=int(lab),markers=len(ix),mass_g=m.sum()*1000,mass_fraction=m.sum()/mass.sum(),cm=center.tolist(),velocity=cv.tolist(),equivalent_diameter_mm=1000*(6*f['volume'][ix].sum()/np.pi)**(1/3),span_mm=(1000*np.ptp(p,axis=0)).tolist()))
    trajectory=np.asarray(flight_table)
    columns='t_s,cm_x_m,cm_y_m,cm_z_m,cm_vx_m_s,cm_vy_m_s,cm_vz_m_s,p_x_Ns,p_y_Ns,p_z_Ns,L_cm_x_kg_m2_s,L_cm_y_kg_m2_s,L_cm_z_kg_m2_s,kinetic_J,gravity_potential_J,mechanical_J,max_damage'
    np.savetxt(d/'projectile_history.csv',trajectory,header=columns,comments='',delimiter=',',fmt='%.16g')
    L_error=np.max(np.linalg.norm(trajectory[:,10:13]-trajectory[0,10:13],axis=1))
    E_error=np.max(abs(trajectory[:,-2]-trajectory[0,-2]))
    assert L_error<1e-11 and E_error<1e-11
    contact=next(row for row in rows if row['stage']=='impact')
    with np.load(d/contact['file']) as splice:
        predicted_x,predicted_v,_,_=flight(a,splice['t'])
        splice_dx=np.linalg.norm(splice['x']-predicted_x,axis=1)
        splice_dv=np.linalg.norm(splice['v']-predicted_v,axis=1)
    assert allfinite and max_pos<1e-10 and max_vel<1e-10 and max_center<=0
    active=~last['broken'];settled=~active;fully_broken_work=np.sum(a['bond_props'][settled,2]*a['bond_props'][settled,4])
    audit=dict(level=tier,n=n,initial_bonds=len(edges),material_mass_kg=mass.sum(),equivalent_packed_density_kg_m3=mass.sum()/a['volume'].sum(),
            initial_effective_porosity=1-cfg['density']/cfg['ice_density'],prepared_log_compaction=float(a['packed_H'][9]),
            prepared_max_stress_Pa=float(np.max(abs(a['packed_tau']))),prepared_damage=float(a['packed_H'][14]),core_clearance_lower_bound_m=float(initialNoContact),
            nominal_ft_Pa=cfg['tensile_strength_Pa'],nominal_Gc_J_m2=cfg['fracture_energy_J_m2'],actual_area_weighted_ft_Pa=float(np.average(a['bond_props'][:,3],weights=a['bond_props'][:,2])),
            actual_area_weighted_Gc_J_m2=float(np.average(a['bond_props'][:,4],weights=a['bond_props'][:,2])),
            flight_max_angular_error_kg_m2_s=L_error,flight_max_energy_error_J=E_error,
            splice_max_marker_position_error_m=float(splice_dx.max()),splice_max_marker_speed_error_m_s=float(splice_dv.max()),
            trajectory_max_error_m=max_pos,trajectory_max_speed_error_m_s=max_vel,apex_s=float(a['launch'][2]/cfg['gravity']),
            apex_height_m=float(a['start'][2]+a['launch'][2]**2/(2*cfg['gravity'])),first_contact_s=tc,
            center_at_contact_m=np.average(flight(a,tc)[0],weights=mass,axis=0).tolist(),dt_s=float(a['dt']),
            all_sampled_fields_finite=bool(allfinite),topology_frames_rebuilt=len(rows),no_rebond=True,max_wall_center_penetration_m=max_center,
            max_sampled_wall_compliance_m=max_pen,final_clods=sorted(groups,key=lambda r:-r['mass_g']),multimarker_mass_fraction=sum(r['mass_fraction'] for r in groups),
            five_marker_mass_fraction=sum(r['mass_fraction'] for r in groups if r['markers']>=5),largest_mass_fraction=stats[-1]['largest_fraction'],
            max_abs_momentum_residual_Ns=max(r['p_residual_Ns'] for r in stats),max_abs_energy_residual_over_impact_kinetic=max(abs(r['energy_residual_J']) for r in stats)/Einc,
            final_energy_residual_over_impact_kinetic=stats[-1]['energy_residual_J']/Einc,incident_kinetic_J=Einc,
            paid_by_fully_failed_bonds_J=float(fully_broken_work),total_fracture_J=stats[-1]['fracture_J'],surviving_damaged_bonds=int(np.sum(active&(last['bond_state'][:,0]>0))))
    assert audit['paid_by_fully_failed_bonds_J'] <= audit['total_fracture_J']+1.e-10
    (d/'independent_audit.json').write_text(json.dumps(audit,indent=2))
    return audit
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tier');q=audit(p.parse_args().tier)
    print({k:v for k,v in q.items() if k!='final_clods'})
