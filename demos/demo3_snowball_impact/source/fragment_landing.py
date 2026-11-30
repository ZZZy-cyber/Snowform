"""Mass-weighted sizes, secondary breakup and spatial distribution of the actual snow clods."""
from pathlib import Path
import json
import sys
import numpy as np

case=Path(sys.argv[1])
initial=np.load(case/'impact/initial.npz')
hand=np.load(case/'impact/handoff.npz')
end=np.load(case/'transport.npz')
m=end['mass']
M=m.sum()
vol0=hand['volume']
vol1=end['volume_final']
history=np.load(case/'transport_ground_history.npz')
first=history['first_floor_s']


def describe(t,x,v,vol,lab):
    largest=[]
    _,inv=np.unique(lab,return_inverse=True)
    sums=np.bincount(inv,weights=m)
    ns=np.bincount(inv)
    V=np.bincount(inv,weights=vol)
    deq=1000*np.cbrt(6*V/np.pi)
    for k in np.argsort(-sums)[:16]:
        ids=np.flatnonzero(inv==k)
        c=np.average(x[ids],axis=0,weights=m[ids])
        rel=x[ids]-c
        covariance=(rel.T*m[ids])@rel/sums[k]
        # Add each parcel's own volume covariance to avoid treating a two-point pair as a thin line.
        r=np.cbrt(3*vol[ids]/(4*np.pi))
        covariance+=np.eye(3)*(m[ids]@(r*r))/(5*sums[k])
        axes=2*np.sqrt(5*np.maximum(0,np.linalg.eigvalsh(covariance)))*1000
        largest.append(dict(marker_count=int(ns[k]),mass_g=float(1000*sums[k]),equivalent_diameter_mm=float(deq[k]),center_m=c.tolist(),ellipsoid_diameters_mm=axes.tolist()))
    return dict(t_s=float(t),multimarker_fraction=float(sums[ns>1].sum()/M), 
                clods_above_10mm=int(((deq>=10)&(ns>1)).sum()),clods_above_15mm=int(((deq>=15)&(ns>1)).sum()),
                mass_fraction_in_clods_ge10mm=float(sums[(deq>=10)&(ns>1)].sum()/M),
                mass_fraction_in_clods_ge15mm=float(sums[(deq>=15)&(ns>1)].sum()/M),ranked=largest)


data={}
for ms in [3,8,15,25,45]:
    rows=json.loads((case/'impact/frames.json').read_text())
    row=min(rows,key=lambda q:abs(q['t']-float(initial['contact_time'])-ms*.001))
    with np.load(case/'impact'/row['file']) as s:
        data[f'impact_plus_{ms}ms']=describe(s['t'],s['x'],s['v'],s['volume'],s['component'])
for label,when in [('first_ground',float(np.min(first[first>0]))),('half_the_mass_at_ground',float(np.load(case/'transport_ground_history.npz')['actual_first_floor_s'].max())),('rest',end['t'][-1])]:
    if label=='half_the_mass_at_ground':
        ids=np.argsort(np.where(history['actual_first_floor_s']<0,np.inf,history['actual_first_floor_s']))
        i=np.searchsorted(np.cumsum(history['mass'][ids]),M*.5)
        when=history['actual_first_floor_s'][ids[i]]
    j=np.argmin(abs(end['t']-when))
    vol=end['volume_frames'][j] if 'volume_frames' in end.files else (vol1 if label=='rest' else vol0)
    data[label]=describe(end['t'][j],end['x'][j],end['v'][j],vol,end['component'][j])
(case/'clump_sizes.json').write_text(json.dumps(data,indent=2)+'\n')
print({k:[round(v['mass_fraction_in_clods_ge10mm'],3),v['clods_above_15mm']] for k,v in data.items()})
