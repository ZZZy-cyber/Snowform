"""Physical-time audit, equivalent internal ice geometry and cross-section data for the film."""
from common import *
from surfaces import Surface,signed_volume
from schedule import inventory
import csv

def write_csv(path,rows):
    with path.open('w') as fp:
        w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
def calc_depth(v,grid,threshold=.005):
    dz=grid['cell_depth_m'][:,:,None];V=(grid['axis'][1]-grid['axis'][0])**2*dz
    depths=(np.arange(v.shape[2])+1)*dz
    return float(np.max(np.where(v/V>=threshold,depths,0)))
def write_pore(a,grid):
    # Closed equivalent-volume prisms centred in their own FV control volume. No crystal shapes inferred.
    m=a['added_kg']-np.clip(a['H_J']/CFG['latent_heat'],0,a['added_kg'])
    i,j,k=np.where(m>1e-30);V=m[i,j,k]/917;ax=grid['axis'];dz=grid['cell_depth_m'][i,j];dx=ax[1]-ax[0];z=grid['height_m'][i,j]-(k+.5)*dz
    scale=np.cbrt(V/(dx*dx*dz))
    center=np.c_[ax[i],ax[j],z];dims=np.c_[dx*scale,dx*scale,dz*scale]
    corners=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])/2
    v=(center[:,None]+dims[:,None]*corners).reshape(-1,3);sides=np.array([[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    f=(8*np.arange(len(i))[:,None,None]+sides[:,[0,1,2,0,2,3]].reshape(1,12,3)).reshape(-1,3)
    # Signed volume per cell with translation to its centre avoids loss of precision on tiny inventories.
    local=(v.reshape(-1,8,3)-center[:,None]);tr=sides[:,[0,1,2,0,2,3]].reshape(-1,3)
    measured=np.einsum('nfi,nfi->nf',local[:,tr[:,0]],np.cross(local[:,tr[:,1]],local[:,tr[:,2]])).sum()/6
    path=OUT/'geometry/final_pore_ice_FV.ply'
    with path.open('wb') as fp:
        fp.write(f'ply\nformat binary_little_endian 1.0\ncomment equivalent-volume control-cell prisms in metres\nelement vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n'.encode())
        fp.write(v.astype('<f8').tobytes());buf=np.empty(len(f),dtype=[('size','u1'),('ids','<i4',(3,))]);buf['size']=3;buf['ids']=f;fp.write(buf.tobytes())
    return dict(occupied_cells=len(i),omitted_mass_kg=float(m[m<=1e-30].sum()),physical_volume_m3=float(m.sum()/917),signed_mesh_volume_m3=float(measured),residual_m3=float(measured-m.sum()/917))
def main():
    folder=OUT/'cache';g=dict(np.load(folder/'grid.npz'));budget=np.genfromtxt(folder/'budget.csv',names=True,delimiter=',');times=budget['time_s']
    chart=Surface(dict(np.load(OUT/'geometry/terrain.npz')));axes=np.loadtxt(folder/'snapshot_times.csv',skiprows=1,delimiter=',')[:,1];rows=[];secl=[];seci=[];temp=[]
    last=dict(np.load(folder/f'state_{len(axes)-1:04d}.npz'))
    # A physical Y plane crossing the strongest integrated internal freezing.
    yidx=int(np.argmax(last['ice_kg'].astype(float).sum((0,2))));dx=g['axis'][1]-g['axis'][0];V=dx**2*g['cell_depth_m'][:,:,None]
    for j,t in enumerate(axes):
        with np.load(folder/f'state_{j:04d}.npz') as q:
            liquid,ice=q['liquid_kg'],q['ice_kg'];fl,fi=q['film_liquid_kg'],q['film_ice_kg'];T=q['T_C']
            di,err=chart.layer(fi/917,chart.ice_basis);interface=chart.base+di;dl,el=chart.layer(fl/1000,chart.prepare(interface,chart.areas(interface)))
            # Independent quadrature of local volume from upper/lower float32 elevations (actual render precision).
            up=(chart.base+di).astype('f4').astype(float);err_mesh=np.dot(chart.planar,up-chart.base)-fi.sum()/917
            idx=min(np.searchsorted(times,t),len(times)-1)
            if idx and abs(times[idx-1]-t)<abs(times[idx]-t):idx-=1
            row={k:float(budget[idx][k]) for k in budget.dtype.names};row.update(time_s=t,skin_normal_peak_m=float(np.max(di*chart.planar/chart.actual)),surface_ice_peak_dz_m=float(di.max()),surface_all_peak_dz_m=float((di+dl).max()),ice_surface_mesh_error_m3=float(err_mesh),max_cell_integral_error_m3=max(el,err),min_T_C=float(T.min()),max_T_C=float(T.max()),pore_ice_front_m=calc_depth(ice/917,g),pore_water_front_m=calc_depth(liquid/1000,g))
            a=g['surface_area_m2'];throat=CFG['throat_void_fraction']*(917*V[:,:,0]-g['skeleton_kg'][:,:,0]);perme=(1+ice[:,:,0]/throat)**-3*np.exp(-fi/(917*a*CFG['seal_scale_m']))
            wet=fl/(fl.sum()+1e-90)
            row['wet_mass_weighted_entry_factor']=float((wet*perme).sum()) if fl.sum()>1e-14 else ''
            rows.append(row);secl.append((liquid[:,yidx,:]/(1000*V[:,yidx,:])).astype('f4'));seci.append((ice[:,yidx,:]/(917*V[:,yidx,:])).astype('f4'));temp.append(T[:,yidx,:])
    write_csv(OUT/'metrics/physical_key_states.csv',rows)
    np.savez_compressed(OUT/'geometry/pore_section.npz',physical_s=axes,x=g['axis'],y=g['axis'][yidx],dz=g['cell_depth_m'][:,yidx],height=g['height_m'][:,yidx],water=secl,ice=seci,temp_C=temp)
    save_json('reports/pore_geometry.json',write_pore(last,g))
    fine=np.genfromtxt(OUT/'metrics/geometry_frames.csv',names=True,delimiter=',');base=rows[-1];native=np.genfromtxt(OUT/'metrics/native_mesh_checks.csv',names=True,delimiter=',')
    save_json('reports/validation_numbers.json',dict(doses=len(CFG['drops']),samples=len(axes),steps=len(budget)-1,capacity_excess_m3=float(np.max(budget['max_post_relief_overfill_m3'])),max_mass_residual_kg=float(np.max(abs(budget['mass_residual_kg']))),max_batch_residual_kg=float(np.max(abs(budget['batch_residual_kg']))),max_energy_residual_J=float(np.max(abs(budget['energy_residual_J']))),peak_pore_liquid_mg=float(budget['pore_liquid_kg'].max()*1e6),peak_external_liquid_mg=float(budget['film_liquid_kg'].max()*1e6),peak_pore_ice_front_mm=max(r['pore_ice_front_m'] for r in rows)*1000,peak_pore_liquid_front_mm=max(r['pore_water_front_m'] for r in rows)*1000,max_local_shell_quadrature_m3=max(r['max_cell_integral_error_m3'] for r in rows),min_T=min(r['min_T_C'] for r in rows),max_T=max(r['max_T_C'] for r in rows),native_max_abs_volume_error_m3={k:float(max(abs(native[k+'_error_m3']))) for k in ['drop','water','ice']},final=base))
if __name__=='__main__':main()
