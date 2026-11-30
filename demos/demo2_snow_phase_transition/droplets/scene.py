"""Build editable optics, surface and studio in metre units. Blender background entry point."""
import sys, math, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import bpy, openvdb
from mathutils import Vector

def mesh(name, xyz, faces, material, smooth=True):
    v=np.asarray(xyz,'f4').reshape(-1,3);f=np.asarray(faces,'i4')
    me=bpy.data.meshes.new(name);me.vertices.add(len(v));me.vertices.foreach_set('co',v.ravel())
    me.loops.add(f.size);me.loops.foreach_set('vertex_index',f.ravel());me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start',np.arange(0,f.size,f.shape[1],dtype='i4'))
    me.update(calc_edges=True)
    if smooth:me.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    ob=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(ob);me.materials.append(material);return ob

def grid_faces(n,m):
    a=np.arange(n*m).reshape(n,m)
    return np.stack([a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,1:]],-1).reshape(-1,4)
def attr(me,name,values):
    v=np.asarray(values,'f4');vec=v.ndim==2 and v.shape[1]==3
    at=me.attributes.new(name,'FLOAT_VECTOR' if vec else 'FLOAT','POINT')
    at.data.foreach_set('vector' if vec else 'value',v.ravel())
def material(name,col,rough,ior=1.45,trans=0):
    mat=bpy.data.materials.new(name);mat.diffuse_color=(*col,1);mat.use_nodes=True;b=mat.node_tree.nodes.get('Principled BSDF')
    for k,v in [('Base Color',(*col,1)),('Roughness',rough),('IOR',ior),('Transmission Weight',trans)]:b.inputs[k].default_value=v
    return mat
def light(name,loc,power,size,color,target,sy=None):
    l=bpy.data.lights.new(name,'AREA');o=bpy.data.objects.new(name,l);bpy.context.scene.collection.objects.link(o)
    o.location=loc;o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    l.energy=power;l.color=color;l.shape='RECTANGLE';l.size=size;l.size_y=sy or size;return o
def camera(name,target,offset,span):
    cam=bpy.data.cameras.new(name);o=bpy.data.objects.new(name,cam);bpy.context.scene.collection.objects.link(o)
    o.location=Vector(target)+Vector(offset);o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    cam.type='ORTHO';cam.ortho_scale=span;cam.clip_start=.00005;cam.clip_end=2
    return o
def lathe(name,profile,mat):
    t=np.arange(72)*2*np.pi/72
    v=np.array([np.c_[r*np.cos(t),r*np.sin(t),np.full(len(t),z)] for r,z in profile])
    a=np.arange(v.shape[0]*v.shape[1]).reshape(v.shape[:2]);a=np.c_[a,a[:,0]]
    f=np.stack([a[:-1,:-1],a[:-1,1:],a[1:,1:],a[1:,:-1]],-1).reshape(-1,4)
    return mesh(name,v,f,mat)
def write_volume(path,grid,origin,pitch):
    v=openvdb.FloatGrid();v.name='core';v.gridClass=openvdb.GridClass.FOG_VOLUME
    tf=openvdb.createLinearTransform(voxelSize=pitch);tf.postTranslate(tuple(origin));v.transform=tf
    v.copyFromArray(np.ascontiguousarray(grid,'f4'),tolerance=1e-7);v.prune();openvdb.write(str(path),grids=[v])
def main():
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
    s.name='Frozen Touch';s.render.engine='CYCLES';s.cycles.samples=256;s.cycles.adaptive_threshold=.045
    s.cycles.use_denoising=True;s.cycles.max_bounces=10;s.cycles.volume_bounces=4;s.cycles.transmission_bounces=8
    s.cycles.seed=19;s.cycles.use_animated_seed=False;s.render.fps=CFG['fps'];s.frame_end=600
    s.render.resolution_x,s.render.resolution_y=CFG['resolution'];s.render.resolution_percentage=100
    s.render.image_settings.color_mode='RGB';s.view_settings.view_transform='AgX';s.view_settings.exposure=-.60;s.unit_settings.system='METRIC'
    s.world=bpy.data.worlds.new('Cold studio');s.world.use_nodes=True;bg=s.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.25,.34,.45,1);bg.inputs[1].default_value=.14
    with bpy.data.libraries.load(str(OUT/'inputs/Natural_Snowpack.blend')) as (src,dst):
        dst.materials=[next(n for n in src.materials if n.startswith(k)) for k in ('Natural snow | archived','Snow volume | RGB')]
    snow,core=dst.materials
    data=dict(np.load(OUT/'geometry/terrain.npz'));axis=data['axis'];x,y=np.meshgrid(axis,axis,indexing='ij');z=data['height']
    keep=(z>.000061)
    f=grid_faces(len(axis),len(axis));f=f[keep.ravel()[f].all(1)];f=f[:,[0,1,2,0,2,3]].reshape(-1,3)
    ob=mesh('Settled snow · original material chart',np.stack([x,y,z],-1),f,snow)
    ref=np.c_[data['u'].ravel(),data['v'].ravel(),z.ravel()]
    attr(ob.data,'reference_m',ref);attr(ob.data,'sampled_top',np.ones(x.size));attr(ob.data,'resolved_ice',data['ice'].ravel());attr(ob.data,'shell_ice_column',data['shell'].ravel());attr(ob.data,'density_kg_m3',data['rho'].ravel())
    pitch=.00085;va=np.arange(-.052,.052,pitch);vz=np.arange(.000425,.035,pitch)
    xx,yy=np.meshgrid(va,va,indexing='ij');hh=terrain(data,xx,yy)
    orig=np.load(OUT/'inputs/original_terrain.npz');rho=interp_grid(orig['rho'],xx,yy,orig['axis'])
    raw=rho[:,:,None]*np.clip((hh[:,:,None]-.0015-vz)/pitch+.5,0,1)
    path=OUT/'geometry/dry.vdb';write_volume(path,raw,[va[0],va[0],vz[0]],pitch)
    np.savez_compressed(OUT/'geometry/volume_reference.npz',axis=va,z=vz,core=raw.astype('f4'),pitch=pitch)
    vo=bpy.data.volumes.new('Bulk scattering density');vo.filepath=str(path);o=bpy.data.objects.new('Optical core · calibrated RGB coefficients',vo);s.collection.objects.link(o);vo.materials.append(core)
    stone=material('Slate · honed graphite',(.042,.059,.072),.76);nt=stone.node_tree;pr=nt.nodes.get('Principled BSDF')
    tc=nt.nodes.new('ShaderNodeTexCoord');n=nt.nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=1900;n.inputs['Detail'].default_value=3
    nt.links.new(tc.outputs['Object'],n.inputs[0]);b=nt.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.31;b.inputs['Distance'].default_value=.00012;nt.links.new(n.outputs[0],b.inputs['Height']);nt.links.new(b.outputs[0],pr.inputs['Normal'])
    bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.004));sl=bpy.context.object;sl.name='Cold slate · −16 °C';sl.dimensions=(.30,.29,.008);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);sl.data.materials.append(stone)
    glass=material('Borosilicate · clear wall',(.993,.999,1),.045,1.474,1)
    profile=np.array([(.47,0),(.74,.035),(.77,.30),(.83,2), (1.24,6),(2.10,11),(2.55,15),(2.55,32),(2.18,32),(2.18,15),(1.79,11),(1.01,6),(.58,2),(.47,.32),(.47,0)])*.001
    pip=lathe('Micropipette · hollow drawn glass',profile,glass)
    pip.rotation_euler[1]=math.radians(12)
    water=material('Water · 0.2 °C · n 1.333',(.998,.999,1),.024,1.333,1)
    ice=material('Refrozen surface water · n 1.311',(.996,.999,1),.11,1.311,1);ice.use_fake_user=True
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=32,radius=1)
    drop=bpy.context.object;drop.name='Water drop · gravitational trajectory';drop.data.materials.append(water)
    for p in drop.data.polygons:p.use_smooth=True
    xy=np.array(CFG['drops'][0]['xy_mm'])*.001;zt=float(terrain(data,*xy));radius=.0019
    pip.location=(*xy,zt+CFG['freefall_height_m']+2*radius);drop.location=(*xy,pip.location.z-radius);drop.scale=(radius,)*3
    # Rest-space exposed crystal tips sample maxima of the archived ice-coverage field.
    rng=np.random.default_rng(2718);xy=rng.uniform(-.050,.050,(62000,2))
    hh=terrain(data,*xy.T);cov=interp_grid(data['ice'],*xy.T,axis)
    use=(np.maximum(abs(xy[:,0]),abs(xy[:,1]))>.0178)&(hh>.001)&(rng.random(len(xy))<(.18+.72*cov));xy=xy[use];hh=hh[use];ng=len(xy)
    ang=rng.uniform(0,2*np.pi,ng);rr=rng.uniform(.000065,.00017,ng);tilt=rng.uniform(-.42,.42,ng)
    rings=[]
    for zscale,rscale in [(-.50,.63),(.05,1.),(.45,.70)]:
        th=ang[:,None]+np.arange(6)*np.pi/3
        xx=np.cos(th)*rr[:,None]*rscale;yy=np.sin(th)*rr[:,None]*rscale
        rings.append(np.stack([xy[:,0,None]+xx,xy[:,1,None]+yy,hh[:,None]+rr[:,None]*(zscale-.17)+xx*tilt[:,None]],-1))
    v=np.stack(rings,axis=1).reshape(-1,3);ff=[]
    for j in range(6):
        for k in (0,6):ff.extend([[k+j,k+(j+1)%6,k+6+(j+1)%6],[k+j,k+6+(j+1)%6,k+6+j]])
    for j in range(1,5):ff.extend([[12,12+j,13+j],[0,j+1,j]])
    ff=(np.array(ff)[None,:,:]+18*np.arange(ng)[:,None,None]).reshape(-1,3)
    frosted=material('Dry grain facets · equivalent-radius ice',(.93,.96,.987),.28,1.311,.68)
    mesh('Exposed dry grains · rest-space ice coverage',v,ff,frosted,False)
    target=(0,0,.029)
    light('Softbox · broad upper left',(-.055,-.024,.065),.19,.049,(1,.95,.87),target,.051)
    light('Sky fill · cool',(0.040,-.021,.070),.10,.065,(.69,.85,1),target)
    light('Long strip · crystal rim',(.012,.055,.058),.22,.053,(.81,.91,1),target,.009)
    light('Sweep · low strip',(-.040,.030,.041),.15,.032,(.92,.96,1),target,.004)
    cams=[camera('01 · Dry snow',(-.002,.002,.025),(.026,-.095,.049),.070),
          camera('02 · Drop and snow',(-.0004,0,.0338),(.011,-.089,.034),.041),
          camera('03 · Contact patch',(0,0,.0265),(.007,-.062,.054),.037),
          camera('04 · Freeze front',(0,-.0005,.0268),(.007,-.062,.054),.032),
          camera('05 · Dry and refrozen',(0,-.0005,.0268),(.007,-.062,.054),.032),
          camera('06 · Grazing light',(0,-.0005,.0268),(.018,-.060,.032),.029)]
    s.camera=cams[0]
    for frame,cam in zip([1,61,271,361,481,541],cams):
        mark=s.timeline_markers.new(cam.name,frame=frame);mark.camera=cam
    bpy.context.preferences.filepaths.save_version=0
    s.render.filepath='//../stills/';s.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'scenes/Dry_studio.blend'),compress=True)
    bpy.ops.file.make_paths_relative();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'scenes/Dry_studio.blend'),compress=True)
if __name__=='__main__':main()

