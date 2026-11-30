"""Independent cache, polygon file, convergence and sealed interface checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation

root=Path(__file__).resolve().parents[1]
geo=np.load(root/'geometry/crystal.npz')
fv=np.load(root/'cache/cells.npz')
state=np.load(root/'cache/state_0000.npz')
q=json.loads((root/'validation/geometry.json').read_text())
cfg=json.loads((root/'config/crystal.json').read_text())
v=geo['vertices_m']
f=geo['triangles']
group=geo['air_pocket_id']
with (root/'geometry/crystal_m.ply').open('rb') as fp:
    while fp.readline()!=b'end_header\n':
        if fp.tell()>4096:
            raise ValueError('PLY header is incomplete')
    pv=np.fromfile(fp,dtype='<f8',count=v.size).reshape(v.shape)
    pt=np.fromfile(fp,dtype=[('size','u1'),('index','<i4',(3,))])
    assert np.array_equal(v,pv) and np.all(pt['size']==3) and np.array_equal(f,pt['index'])
checks=[]
for k in range(q['air_pockets']+1):
    face=f[group==k]
    used,mapped=np.unique(face,return_inverse=True)
    local=mapped.reshape(-1,3)
    edge=local[:,[0,1,1,2,2,0]].reshape(-1,2)
    undirected=np.sort(edge,axis=1)
    _,inverse,incidence=np.unique(undirected,axis=0,return_counts=True,return_inverse=True)
    directed=np.where(edge[:,0]<edge[:,1],1,-1)
    assert np.all(incidence==2) and not np.bincount(inverse.ravel(),weights=directed).any()
    graph=coo_matrix((np.ones(len(edge),bool),edge.T),shape=(len(used),len(used)))
    assert connected_components(graph,directed=False,return_labels=False)==1
    xyz=v[face]
    amount=np.einsum('ij,ij->i',xyz[:,0],np.cross(xyz[:,1],xyz[:,2])).sum()/6
    assert (amount>0)==(k==0)
    checks.append(float(amount))
assert abs(sum(checks)-fv['volume_m3'].sum())<1e-21
assert abs(sum(checks[1:])+fv['void_volume_m3'].sum())<1e-22
assert np.allclose(state['ice_mass_kg'],fv['volume_m3']*cfg['ice_density_kg_m3'],rtol=1e-13,atol=0)
assert np.all(state['liquid_mass_kg']==0) and not state['contact'] and float(state['solar_DNI_W_m2'])==0
assert np.all(state['temperature_K']==cfg['initial_temperature_K'])
expected=state['ice_mass_kg']*cfg['ice_heat_capacity_J_kgK']*(state['temperature_K']-273.15)
assert np.array_equal(expected,state['enthalpy_J'])
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--geometry-only', action='store_true',
                    help='Check the mesh, material volumes and initial state built by build.py')
if parser.parse_args().geometry_only:
    print(f"Verified {len(v)} vertices, {len(checks)-1} closed air pockets and initial enthalpy.")
    raise SystemExit(0)
levels=json.loads((root/'validation/resolution.json').read_text())
coarse,chosen,fine=levels
assert len({s['euler_characteristic'] for s in levels})==1 and len({s['air_pockets'] for s in levels})==1
result=dict(component_signed_volumes_m3=checks,closed_air_boundaries=len(checks)-1,
            cavity_volume_residual_m3=sum(checks[1:])+fv['void_volume_m3'].sum(),
            mass_change_8_to_5_5_percent=100*(fine['mass_kg']/chosen['mass_kg']-1),
            exposed_area_change_8_to_5_5_percent=100*(fine['exterior_area_m2']/chosen['exterior_area_m2']-1),
            void_volume_change_8_to_5_5_percent=100*(fine['enclosed_air_volume_m3']/chosen['enclosed_air_volume_m3']-1))
pairs=[]
for name in ('micro_with_air','micro_index_matched'):
    pairs.append(np.asarray(Image.open(root/'validation'/(name+'.png')).convert('RGB'),float))
delta=np.abs(pairs[0]-pairs[1]).mean(axis=-1)
result['micro_AB_mean_RGB_DN']=float(delta.mean())
result['micro_AB_pixel_fraction_delta_gt_12']=float((delta>12).mean())
assert delta.mean()>1
# Compare differences on projected internal interfaces against the surrounding image.
cam=json.loads((root/'validation/scene.json').read_text())['cameras']['D · Growth structures']
world=np.array(cam['world_matrix'])
local=(v-world[:3,3])@world[:3,:3]
height,width=delta.shape
u=width*(.5+local[:,0]/cam['span_m'])
w=height*.5-width*local[:,1]/cam['span_m']
pix=np.column_stack((u,w))
support=Image.new('1',(width,height))
draw=ImageDraw.Draw(support)
for face in f[group>0]:
    coords=pix[face]
    if np.all(coords.max(axis=0)>0) and np.all(coords.min(axis=0)<[width,height]):
        draw.polygon([tuple(x) for x in coords],fill=1)
support=binary_dilation(np.asarray(support),iterations=3)
result['micro_AB_pocket_projection_fraction']=float(support.mean())
result['micro_AB_mean_delta_on_projected_pockets']=float(delta[support].mean())
result['micro_AB_mean_delta_elsewhere']=float(delta[~support].mean())
assert result['micro_AB_mean_delta_on_projected_pockets']>result['micro_AB_mean_delta_elsewhere']
for stem in ('portrait','micro','grazing','detail'):
    with Image.open(root/'renders'/(stem+'.png')) as im:
        assert im.size==(1920,1200)
        a=np.asarray(im.convert('RGB'))
        result[stem]=dict(size=list(im.size),white_clip_fraction=float((a.min(axis=2)>=254).mean()),
                          black_fraction=float((a.max(axis=2)<=2).mean()))
(root/'validation/checks.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='component_signed_volumes_m3'})
