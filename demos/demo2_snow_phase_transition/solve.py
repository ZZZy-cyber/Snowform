"""Run the FV model, then encode static and dynamic state separately without losing restart data."""
from common import *
import subprocess, os, hashlib
from shutil import which
def main():
    cache=OUT/'cache';c=CFG
    cache.mkdir(parents=True, exist_ok=True)
    (OUT/'metrics').mkdir(exist_ok=True)
    with np.load(SRC/'inputs/grid.npz') as initial:
        initial['height_m'].astype('float64').tofile(cache/'height.bin')
        initial['rho_kg_m3'].astype('float64').tofile(cache/'density.bin')
    keys=['cells_xy','cells_depth','pitch_m','dt_s','max_time_s','temperature_snow_c','temperature_air_c','temperature_slate_c','temperature_water_c','ice_density','water_density','ice_heat_capacity','water_heat_capacity','latent_heat','air_h_w_m2k','entry_m_s','gravity_m_s','capillary_m2_s']
    rows=[' '.join(str(c[k]) for k in keys)]
    for d in c['drops']:rows.append(' '.join(map(str,[d['impact_s'],d['diameter_mm']*.001,*[a*.001 for a in d['xy_mm']]])))
    (cache/'params.txt').write_text('\n'.join(rows)+'\n')
    exe=cache/'solver'
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3',str(SRC/'solver.cpp'),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],cwd=cache,check=True)
    grid=np.load(SRC/'inputs/grid.npz');sk=grid['skeleton_kg'];vol=DX**2*grid['cell_depth_m'][:,:,None]
    q=np.genfromtxt(cache/'snapshot_times.csv',names=True,delimiter=',')
    for j,t in q:
        path=cache/f'raw_{int(j):04}.bin';a=np.fromfile(path)
        m,H,f,fh=np.split(a,[N*N*K,2*N*N*K,2*N*N*K+N*N]);m=m.reshape(N,N,K);H=H.reshape(m.shape);f=f.reshape(N,N);fh=fh.reshape(f.shape)
        l=np.clip(H/c['latent_heat'],0,m);i=m-l;den=(sk+i)*c['ice_heat_capacity']+l*c['water_heat_capacity']
        temp=(H-c['latent_heat']*l)/den
        por=1-(sk+i)/c['ice_density']/vol;sat=l/(c['water_density']*vol*por)
        base=grid['rho_kg_m3']*.001;k0=np.where(base<.156,.023+.234*base,.138-1.01*base+3.233*base**2)
        cond=k0+.55*l/(1000*vol)+1.10*i/(917*vol)
        fl=np.clip(fh/c['latent_heat'],0,f);fi=f-fl
        occ=(l/1000+i/917)/(vol-sk/917)
        # Air/ice interface cross section under an effective pore-filling closure.
        retention=np.clip(1-occ,0,1)**1.5
        np.savez_compressed(cache/f'state_{int(j):04}.npz',time_s=t,added_kg=m,H_J=H,T_C=temp.astype('f4'),liquid_kg=l.astype('f4'),ice_kg=i.astype('f4'),porosity=por.astype('f4'),saturation=sat.astype('f4'),k_W_mK=cond.astype('f4'),scatter_ratio=retention.astype('f4'),film_mass_kg=f,film_H_J=fh,film_liquid_kg=fl,film_ice_kg=fi)
        path.unlink()
    a=np.genfromtxt(cache/'budget.csv',delimiter=',',names=True);last=a[-1]
    def pick(t):return int(np.argmin(abs(q['time_s']-t)))
    frac=a['new_ice_kg']/np.maximum(a['input_kg'],1e-30)
    mid=a['time_s'][np.flatnonzero((a['time_s']>c['drops'][-1]['impact_s']+.01)&(frac>=.5))[0]] if np.any((a['time_s']>c['drops'][-1]['impact_s']+.01)&(frac>=.5)) else a['time_s'][-1]
    idx=[0,pick(.062),pick(c["drops"][-1]["impact_s"]+.10),pick(mid),len(q)-1]
    save_json('metrics/selection.json',dict(indices=idx,times_s=q['time_s'][idx].tolist(),end_s=float(q['time_s'][-1])))
    save_json('metrics/closure.json',dict(steps=len(a)-1,snapshots=len(q),peak_mass_residual_kg=float(np.max(abs(a['mass_residual_kg']))),peak_energy_residual_J=float(np.max(abs(a['energy_residual_J']))),final={k:float(last[k]) for k in a.dtype.names}))
if __name__=='__main__':main()

