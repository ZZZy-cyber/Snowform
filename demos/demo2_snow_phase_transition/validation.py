from common import *
import subprocess,tempfile,shutil,csv
from scipy.ndimage import label
def check_operators():
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);n,k,dx=5,5,.000625
        np.full(n*n,k*dx).tofile(d/'height.bin');np.full(n*n*k,155.).tofile(d/'density.bin')
        (d/'params.txt').write_text(f'{n} {k} {dx} .02 1 -10 -10 -10 .25 917 1000 2100 4200 333500 9 .0003 .0012 .00000065\n')
        subprocess.run(['c++','-std=c++17','-O3',str(SRC/'tests.cpp'),'-o',str(d/'tests')],check=True)
        result=subprocess.check_output([str(d/'tests')],cwd=d,text=True)
    return result.strip()

def run():
    result = check_operators()
    cache = OUT/'cache'
    lod=np.load(SRC/'inputs/grid.npz');vol=lod['cell_depth_m'][:,:,None]*DX**2
    snapshots=np.loadtxt(cache/'snapshot_times.csv',delimiter=',',skiprows=1)
    stats=[]; Tmin=0.;Tmax=-100.;cap_error=0.
    for j,t in snapshots:
        with np.load(cache/f'state_{int(j):04}.npz') as q:
            assert np.isfinite(q['H_J']).all() and np.isfinite(q['T_C']).all()
            m=q['added_kg'];ice=q['ice_kg'];liq=q['liquid_kg'];sat=q['saturation']
            cap_error=max(cap_error,float(np.max((m+lod['skeleton_kg'])/917-vol)))
            Tmin=min(Tmin,float(q['T_C'].min()));Tmax=max(Tmax,float(q['T_C'].max()))
            assert np.min(sat)>=-1e-8 and np.max(sat)<=1.00001
            assert np.max(abs(ice+liq-m))<1e-12
            vf=ice/(917*vol)
            wet=q['film_liquid_kg']/(1000*DX**2)
            stats.append(dict(time_s=float(t),peak_film_mm=float(1000*wet.max()),wet_film_area_mm2=float((wet>40e-6).sum()*DX**2*1e6),
                  pore_ice_mg=float(1e6*ice.sum(dtype='d')),surface_ice_mg=float(1e6*q['film_ice_kg'].sum()),
                  liquid_mg=float(1e6*(liq.sum(dtype='d')+q['film_liquid_kg'].sum())),surface_ice_footprint_mm2=float(np.sum(vf[:,:,0]>.04)*DX**2*1e6),
                  max_ice_depth_mm=float(np.max(np.where(vf>.005,(np.arange(K)+.5)*lod['cell_depth_m'][:,:,None]*1000,0)))))
    closure=json.loads((OUT/'metrics/closure.json').read_text())
    expected=sum(np.pi/6*(d['diameter_mm']/1000)**3*CFG['water_density'] for d in CFG['drops'])
    assert abs(expected-closure['final']['input_kg'])<2e-14 and cap_error<1e-15
    assert closure['peak_mass_residual_kg']<1e-12 and closure['peak_energy_residual_J']<1e-6
    save_json('metrics/validation.json',dict(coupons=result.strip(),dose_kg=expected,capacity_excess_m3=cap_error,pore_min_C=Tmin,pore_max_C=Tmax,
        peak_wet_area_mm2=max(r['wet_film_area_mm2'] for r in stats),peak_water_thickness_mm=max(r['peak_film_mm'] for r in stats),states=stats))
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--operators-only', action='store_true')
    if parser.parse_args().operators_only:
        print(check_operators())
    else:
        run()

