"""Blender background script. Build a portable SI studio or render an existing one."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from striations import add_striae
BLEND = ROOT/'scenes/Snowform_Demo4_Crystal.blend'
NAMES = {'portrait':'A · Whole crystal', 'grazing':'B · Low incidence', 'detail':'C · Branch junctions', 'micro':'D · Growth structures'}


def point(obj,target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def node_material(name, color, roughness, ior, transmission):
    # Same dielectric parameter convention as Demo 2-R scene.material, independent data.
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*color,1)
    p = m.node_tree.nodes.get('Principled BSDF')
    for key,value in [('Base Color',(*color,1)),('IOR',ior),('Roughness',roughness),
                      ('Transmission Weight',transmission)]:
        p.inputs[key].default_value=value
    return m,p


def camera(name,offset,target,span):
    cam = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name,cam)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (Vector(offset)+Vector(target))*.001
    point(obj,Vector(target)*.001)
    cam.type='ORTHO'
    cam.ortho_scale=span*.001
    cam.clip_start=.00003
    cam.clip_end=.50
    return obj


def area(name,position,target,power,size,color):
    lamp=bpy.data.lights.new(name,'AREA')
    obj=bpy.data.objects.new(name,lamp)
    bpy.context.scene.collection.objects.link(obj)
    obj.location=Vector(position)*.001
    point(obj,Vector(target)*.001)
    lamp.shape='RECTANGLE'
    lamp.size,lamp.size_y=np.array(size)*.001
    lamp.energy=power
    lamp.color=color
    return obj


def studio():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cfg=json.loads((ROOT/'config/crystal.json').read_text())
    geo=np.load(ROOT/'geometry/crystal.npz')
    s=bpy.context.scene
    s.name='Snowform IV · Pre-dawn optical bench'
    s.unit_settings.system='METRIC'
    s.unit_settings.length_unit='MILLIMETERS'
    s.render.engine='CYCLES'
    s.cycles.device='CPU'
    s.cycles.samples=96
    s.cycles.use_denoising=True
    s.cycles.denoising_use_gpu=False
    s.cycles.seed=173
    s.cycles.max_bounces=14
    s.cycles.transmission_bounces=12
    s.cycles.glossy_bounces=8
    s.cycles.adaptive_threshold=.025
    s.render.resolution_x,s.render.resolution_y=1920,1200
    s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='8'
    s.view_settings.view_transform='AgX'
    s.view_settings.exposure=0.
    s.world=bpy.data.worlds.new('Pre-dawn sky · diffuse fill')
    s.world.use_nodes=True
    bg=s.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.24,.38,.60,1)
    bg.inputs[1].default_value=.18
    # Bulk is optically clear on this path length. Relief in the mesh supplies most normals.
    ice,shader=node_material('Ice Ih · clear basal and prism facets',(.998,.999,1.0),
                             cfg['ice_roughness'],cfg['ice_IOR'],1.)
    nt=ice.node_tree
    tex=nt.nodes.new('ShaderNodeTexCoord')
    noise=nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=125000
    noise.inputs['Detail'].default_value=1.6
    b=nt.nodes.new('ShaderNodeBump')
    b.inputs['Strength'].default_value=.31
    b.inputs['Distance'].default_value=.00000086
    nt.links.new(tex.outputs['Object'],noise.inputs['Vector'])
    nt.links.new(noise.outputs['Fac'],b.inputs['Height'])
    nt.links.new(b.outputs['Normal'],shader.inputs['Normal'])
    add_striae(ice,b,tex)
    tex.location=(-800,-200)
    noise.location=(-600,-200)
    b.location=(-330,-180)
    v=geo['vertices_m'].astype('f4')
    f=geo['triangles']
    mesh=bpy.data.meshes.new('Closed prism and basal faces · m')
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set('co',v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set('vertex_index',f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype='i4'))
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(f),dtype=bool))
    mesh.set_sharp_from_angle(angle=math.radians(28))
    obj=bpy.data.objects.new('Hero · stellar dendrite',mesh)
    s.collection.objects.link(obj)
    mesh.materials.append(ice)
    ids=geo['air_pocket_id']
    recess,_=node_material('Ice-air · enclosed growth pockets',(.998,.999,1.),.037,cfg['ice_IOR'],1.)
    mesh.materials.append(recess)
    mesh.polygons.foreach_set('material_index',(ids>0).astype('i4'))
    pocket_attr=mesh.attributes.new('air_pocket_id','INT','FACE')
    pocket_attr.data.foreach_set('value',ids)
    # Outermost growth fronts carry a wider microfacet slope distribution.
    radius=np.linalg.norm(v[:,:2],axis=1)/(.001*cfg['mean_radius_mm'])
    finish=.061+.092*np.clip(radius,0,1)**1.4
    weights=np.load(ROOT/'geometry/optical_axes.npz')['growth_axis_weights']
    axis_attr=mesh.attributes.new('growth_axis_weights','FLOAT_VECTOR','POINT')
    axis_attr.data.foreach_set('vector',weights.ravel())
    rough_attr=mesh.attributes.new('basal_roughness','FLOAT','POINT')
    rough_attr.data.foreach_set('value',finish.astype('f4'))
    attr_node=nt.nodes.new('ShaderNodeAttribute')
    attr_node.attribute_name='basal_roughness'
    attr_node.location=(-330,60)
    nt.links.new(attr_node.outputs['Fac'],shader.inputs['Roughness'])
    a=mesh.attributes.new('thermal_cell','INT','FACE')
    a.data.foreach_set('value',geo['surface_cell'])
    mesh.update()
    obj['mass_kg']=json.loads((ROOT/'validation/geometry.json').read_text())['mass_kg']
    obj['physical_time_s']=0.
    bpy.ops.mesh.primitive_plane_add(size=.18,location=(0,0,-.0055))
    plate=bpy.context.object
    plate.name='Macro bench · midnight slate'
    mat=bpy.data.materials.new('Bench · blue-black diffuse target')
    mat.use_nodes=True
    diffuse=mat.node_tree.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value=(.003,.006,.011,1)
    mat.node_tree.links.new(diffuse.outputs[0],mat.node_tree.nodes['Material Output'].inputs['Surface'])
    plate.data.materials.append(mat)
    area('North sky · large cool reflection',(-3.4,3.4,5.8),(0,0,0),.0026,(5,1.9),(.70,.84,1))
    area('Clear sky · rim strip',(3.8,1.6,2.1),(0,0,0),.0017,(1.0,4.8),(.80,.93,1))
    area('Horizon · grazing reflection',(-4.4,-1.1,1.35),(0,0,0),.0012,(.85,4.6),(.78,.93,1))
    area('Zenith · narrow facet reflection',(-1.3,3.1,6.7),(0,0,0),.0019,(2.2,5.7),(.92,.94,1))
    area('Overcast opening · broad blue sky',(1.2,3.1,4.8),(0,0,0),.00135,(6.7,5.3),(.60,.79,1))
    area('Snow bounce · low blue fill',(0,-3.8,-1.5),(0,0,0),.00068,(5.8,2.1),(.49,.72,1))
    area('Backdrop · pool below the specimen',(-4,3,-2.6),(-2,1,-5.5),.00042,(3.2,3.8),(.48,.71,.93))
    camera(NAMES['grazing'],(1.1,-9.6,3.45),(0,0,0),5.35)
    camera(NAMES['detail'],(-1.4,-5.4,7.6),(.44,.58,0),2.7)
    camera(NAMES['micro'],(.75,-2.5,6.9),(.93,-.245,0),.94)
    s.camera=camera(NAMES['portrait'],(.2,-3.0,10.9),(0,0,0),6.98)
    # Store the useful view in the .blend on first open.
    for area3d in bpy.context.screen.areas:
        if area3d.type=='VIEW_3D':
            space=area3d.spaces.active
            space.clip_start=.00001
            space.clip_end=.5
            space.region_3d.view_perspective='CAMERA'
            space.overlay.show_overlays=False
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    s.render.filepath='//../renders/portrait.png'
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type='NONE'
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)


def render(keys, preview):
    s=bpy.context.scene
    if preview:
        s.render.resolution_percentage=40
        s.cycles.samples=40
    for key in keys:
        s.camera=bpy.data.objects[NAMES[key]]
        out=(ROOT/'iterations' if preview else ROOT/'renders')/(key+'.png')
        s.render.filepath=str(out)
        start=time.monotonic()
        bpy.ops.render.render(write_still=True)
        print(f'RENDER {key} {s.render.resolution_percentage}% {s.cycles.samples} samples {time.monotonic()-start:.2f} s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--views',nargs='+',choices=NAMES)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if args.build:
        studio()
    if args.views:
        render(args.views,args.preview)
