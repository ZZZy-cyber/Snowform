"""Build editable Gate 1 geometry and render the release state on the local device."""
import sys, math, json, argparse
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
sys.path.insert(0,str(SRC))
from configuration import ROOT,OUT
sys.path[:0]=[str(SRC),str(ROOT/'demos/demo4_snowflake_melting/source'),
              str(ROOT/'demos/demo2_snow_phase_transition/droplets')]
from studio import point, area, node_material
from device import configure
from specimen import surface, bubbles, volume, mass_properties, FACETS, CUT, SHEAR
from configuration import CHIPPED,SOLAR_DEG,WINDOW_X,WINDOW_CENTER_Z,WINDOW_CENTER_Y,WINDOW_WIDTH_Y,WINDOW_HEIGHT,SHADE_TRANSMISSION

def mesh(name,v,f,materials,ids=None):
    data=bpy.data.meshes.new(name)
    data.from_pydata(v,[],f)
    data.update()
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    for mat in materials: data.materials.append(mat)
    if ids is not None: data.polygons.foreach_set('material_index',ids)
    return obj

def glass(name,inside,outside):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    nodes=mat.node_tree.nodes
    bs=nodes.new('ShaderNodeBsdfGlass')
    bs.inputs['IOR'].default_value=inside/outside
    bs.inputs['Roughness'].default_value=.001
    out=next((n for n in nodes if n.type=='OUTPUT_MATERIAL'),None) or nodes.new('ShaderNodeOutputMaterial')
    mat.node_tree.links.new(bs.outputs[0],out.inputs['Surface'])
    return mat

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.engine='CYCLES'
    configure(s)
    s.unit_settings.system='METRIC'
    s.cycles.samples=32
    s.cycles.max_bounces=24
    s.cycles.transmission_bounces=22
    s.cycles.use_denoising=True
    s.world=bpy.data.worlds.new('Neutral studio')
    s.world.use_nodes=True
    s.world.node_tree.nodes['Background'].inputs[0].default_value=(.36,.39,.43,1)
    s.world.node_tree.nodes['Background'].inputs[1].default_value=.45
    ga=glass('Air to crown glass',1.517,1.00027)
    gw=glass('Water to crown glass',1.517,1.333)
    wa=glass('Air to water',1.333,1.00027)
    # One shared wet glass boundary. A closed box of water would duplicate that surface.
    from meniscus import HALF,wall_map,wall_height
    pos,_=wall_map();axis=np.r_[-pos[:0:-1],pos];x,y=np.meshgrid(axis,axis,indexing='ij')
    xy=np.stack((x,y),-1).reshape(-1,2);index=np.arange(len(xy)).reshape(x.shape)
    border=np.r_[index[:,0],index[-1,1:],index[-2::-1,-1],index[0,-2:0:-1]]
    boundary=xy[border]/HALF;edge=.125+wall_height(xy[border]);n=len(border)
    verts=[];faces=[];ids=[]
    for radius,z in [(.10,0),(.10,.20),(HALF,.20),(HALF,edge),(HALF,.005)]:
        verts.extend(np.column_stack((radius*boundary,np.broadcast_to(z,n))).tolist())
    for k in range(4):
        for j in range(n):
            nxt=(j+1)%n
            faces.append((n*k+j,n*k+nxt,n*(k+1)+nxt,n*(k+1)+j));ids.append(int(k==3))
    faces.extend([tuple(reversed(range(n))),tuple(range(4*n,5*n))]);ids.extend([0,1])
    tank=mesh('Tank • 5 mm crown glass',verts,faces,[ga,gw],np.array(ids,'i'))
    bevel=tank.modifiers.new('1 mm ground edges','BEVEL')
    bevel.width=.001;bevel.segments=5
    tank.modifiers.new('Broad polished faces','WEIGHTED_NORMAL')
    quads=np.stack((index[:-1,:-1],index[1:,:-1],index[1:,1:],index[:-1,1:]),-1).reshape(-1,4)
    mesh('Free surface • contact line',np.column_stack((xy,.125+wall_height(xy))).tolist(),quads.tolist(),[wa])
    v,f=surface()
    centers,radii,axes=bubbles()
    ice=mesh('Ice • material reference frame',v.tolist(),f.tolist(),[glass('Ice in air',1.311,1.00027)])
    for p in ice.data.polygons:p.use_smooth=True
    ice.rotation_euler=np.radians((12,8,5))
    rot=np.array(ice.rotation_euler.to_matrix())
    ice.location.z=.125+float(wall_height(np.zeros((1,2)))[0])+.05-(v@rot.T)[:,2].min()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=10,ring_count=6)
    unit=bpy.context.object
    points=np.array([p.co[:] for p in unit.data.vertices])
    polygons=[p.vertices[:] for p in unit.data.polygons]
    bpy.data.objects.remove(unit,do_unlink=True)
    bv=[];bf=[]
    for center,rad,axis in zip(centers,radii,axes):
        q=np.array(Vector(axis).to_track_quat('Z','Y').to_matrix())
        off=len(bv)
        bv.extend((points*rad)@q.T+center)
        bf.extend([tuple(off+i for i in face) for face in polygons])
    bubble=mesh('Enclosed air • growth bands',bv,bf,[glass('Sealed air in ice',1.00027,1.311)])
    bubble.parent=ice
    for p in bubble.data.polygons:p.use_smooth=True
    void=np.sum(4*np.pi/3*np.prod(radii,axis=1))
    np.savez_compressed(OUT/'specimen.npz',vertices=v,faces=f,centers=centers,radii=radii,axes=axes)
    (OUT/'specimen.json').write_text(json.dumps(dict(ice_volume_m3=volume(v,f),analytic_air_volume_m3=void,
        mass_kg=917*(volume(v,f)-void),bubbles=len(axes),water_mass_kg=.19**2*.12*998,
        release_water_height_m=.125+float(wall_height(np.zeros((1,2)))[0]),release_center_m=list(ice.location)),indent=2))
    if CHIPPED:
        com,I=mass_properties()
        from configuration import CHISELED
        from chisel import BLOWS
        np.savetxt(OUT/'rigid_model.txt',np.r_[com,I.ravel(),np.c_[FACETS,CUT].ravel(),SHEAR[2,:2],BLOWS.ravel() if CHISELED else []])
        # Exact sampled envelope support for rigid tank contact.
        np.savetxt(OUT/'collision_support.txt',surface(8)[0])
    stone,bs=node_material('Honed limestone',(.42,.42,.40),.72,1.48,0)
    tex=stone.node_tree.nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=290
    bump=stone.node_tree.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.11
    bump.inputs['Distance'].default_value=.00012
    stone.node_tree.links.new(tex.outputs['Fac'],bump.inputs['Height']);stone.node_tree.links.new(bump.outputs[0],bs.inputs['Normal'])
    bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.009))
    slab=bpy.context.object;slab.name='Honed limestone • receiver';slab.dimensions=(.60,.50,.018)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    slab.data.materials.append(stone)
    bevel=slab.modifiers.new('Honed perimeter','BEVEL');bevel.width=.002;bevel.segments=4
    bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.01805))
    bpy.context.object.data.materials.append(node_material('Neutral sweep',(.12,.13,.14),.88,1.45,0)[0])
    bpy.ops.object.light_add(type='SUN');sun=bpy.context.object
    sun.rotation_euler=(0,math.radians(SOLAR_DEG[0]),math.radians(SOLAR_DEG[1]));sun.data.angle=math.radians(.53);sun.data.energy=2.1
    if CHIPPED:
        # Four neutral-density window sections leave the same rectangular clear opening as the photon emitter.
        ymin,ymax=WINDOW_CENTER_Y-WINDOW_WIDTH_Y/2,WINDOW_CENTER_Y+WINDOW_WIDTH_Y/2
        zmin,zmax=WINDOW_CENTER_Z-WINDOW_HEIGHT/2,WINDOW_CENTER_Z+WINDOW_HEIGHT/2
        shade=bpy.data.materials.new('Neutral daylight attenuation');shade.use_nodes=True
        node=shade.node_tree.nodes.new('ShaderNodeBsdfTransparent')
        node.inputs[0].default_value=(SHADE_TRANSMISSION,)*3+(1,)
        shade.node_tree.links.new(node.outputs[0],shade.node_tree.nodes.get('Material Output').inputs[0])
        for i,(ya,yb,za,zb) in enumerate([(-2,2,-2,zmin),(-2,2,zmax,2),(-2,ymin,zmin,zmax),(ymax,2,zmin,zmax)]):
            ob=mesh('Off-camera daylight aperture '+str(i),[(WINDOW_X,ya,za),(WINDOW_X,yb,za),(WINDOW_X,yb,zb),(WINDOW_X,ya,zb)],[(0,1,2,3)],[shade])
            ob.visible_camera=False;ob.visible_glossy=False;ob.visible_transmission=False;ob.visible_diffuse=False
    area('Broad window',(-260,160,350),(0,0,115),2.5,(230,400),(.94,.97,1))
    area('Rim strip',(250,130,240),(0,0,115),1.5,(38,320),(1,.98,.93))
    bpy.ops.object.camera_add(location=(.55,-.90,.42))
    cam=bpy.context.object;cam.data.lens=64;cam.data.clip_start=.001;point(cam,(0,0,.106));s.camera=cam
    s.render.resolution_x=960;s.render.resolution_y=540;s.render.resolution_percentage=100
    s.render.fps=30;s.render.image_settings.file_format='PNG'
    s.render.filepath=str(OUT/'release.png')
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'Frozen_Prism.blend'),compress=True)
    bpy.ops.render.render(write_still=True)
    s.view_layers[0].material_override=node_material('Clay',(.65,.66,.68),.6,1.45,0)[0]
    # Cutaway clay view makes the water and ice visible behind opaque walls.
    tank.hide_render=True
    s.render.filepath=str(OUT/'release_clay_cutaway.png')
    bpy.ops.render.render(write_still=True)

if __name__=='__main__': build()
