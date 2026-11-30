"""Bake the physical cache into an editable, standalone Blender scene, in metres."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))


def material(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = roughness
    return mat


def grains(scene, xyz, diam):
    mesh = bpy.data.meshes.new('Measured diameters and grain centers')
    mesh.from_pydata(xyz[0].tolist(), [], [])
    mesh.update()
    obj = bpy.data.objects.new('雪粒 · 顶点序号为粒子 ID', mesh)
    scene.collection.objects.link(obj)
    radii = mesh.attributes.new('radius_m', 'FLOAT', 'POINT')
    radii.data.foreach_set('value', np.asarray(diam/2, dtype='f'))
    obj.shape_key_add(name='Release')
    keys = obj.data.shape_keys
    keys.use_relative = False
    keys.key_blocks[0].interpolation = 'KEY_LINEAR'
    for frame, coords in enumerate(xyz, 1):
        if frame > 1:
            key = obj.shape_key_add(name=f'Sample {frame:03d}')
            key.data.foreach_set('co', coords.ravel())
            key.interpolation = 'KEY_LINEAR'
        keys.eval_time = keys.key_blocks[-1].frame
        keys.keyframe_insert(data_path='eval_time', frame=frame)
    nodes = bpy.data.node_groups.new('雪粒 · 以实径实例化', 'GeometryNodeTree')
    for io in ('INPUT', 'OUTPUT'):
        nodes.interface.new_socket(name='Geometry', in_out=io, socket_type='NodeSocketGeometry')
    add, link = nodes.nodes.new, nodes.links.new
    inputs, out = add('NodeGroupInput'), add('NodeGroupOutput')
    radius = add('GeometryNodeInputNamedAttribute')
    radius.data_type = 'FLOAT'
    radius.inputs['Name'].default_value = 'radius_m'
    ice = material('颗粒冰 · 散射白', (.79,.88,.91), .48)
    ico = add('GeometryNodeMeshIcoSphere')
    ico.inputs['Radius'].default_value = 1.
    ico.inputs['Subdivisions'].default_value = 2
    set_mat = add('GeometryNodeSetMaterial')
    set_mat.inputs['Material'].default_value = ice
    link(ico.outputs['Mesh'], set_mat.inputs['Geometry'])
    instance = add('GeometryNodeInstanceOnPoints')
    link(inputs.outputs[0], instance.inputs['Points'])
    link(set_mat.outputs['Geometry'], instance.inputs['Instance'])
    link(radius.outputs['Attribute'], instance.inputs['Scale'])
    output = instance.outputs['Instances']
    link(output,out.inputs[0])
    obj.modifiers.new('Actual-size ice grains', 'NODES').node_group = nodes
    return obj


def main(cache, output, camera_cache=None, surface_folder=None):
    with np.load(cache) as data:
        xyz, diam, t = (data[k] for k in ('xyz','diameter_m','time_s'))
        stats = json.loads(str(data['stats']))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    camera_xyz=xyz
    if camera_cache is not None:
        with np.load(camera_cache) as reference:
            np.testing.assert_array_equal(reference['time_s'],t)
            camera_xyz=reference['xyz']
    if surface_folder is None:
        obj=grains(scene,xyz,diam)
    else:
        from grain_drop_appearance import material_cells
        obj=material_cells(scene,surface_folder)
    bpy.ops.mesh.primitive_plane_add(size=1.)
    plate = bpy.context.object
    plate.name = '硬质水平底板 · Z=0'
    plate.data.materials.append(material('蓝灰哑光板', (.058,.098,.115), .85))
    # Etched lines on the plate give the tracking shot a metric reference.
    verts, faces = [], []
    for u in np.arange(-.14,.141,.005):
        for axis in (0,1):
            quad=[(u-.000012,-.16),(u+.000012,-.16),(u+.000012,.16),(u-.000012,.16)]
            faces.append(tuple(range(len(verts),len(verts)+4)))
            verts.extend([(p[axis],p[1-axis],.0000003) for p in quad])
    marks=bpy.data.meshes.new('5 mm engravings')
    marks.from_pydata(verts,[],faces)
    grid=bpy.data.objects.new('底板刻线 · 5 mm', marks)
    scene.collection.objects.link(grid)
    marks.materials.append(material('底板刻线', (.105,.163,.165), .8))
    world = bpy.data.worlds.new('冷色环境光');scene.world=world
    world.use_nodes=True
    world.node_tree.nodes['Background'].inputs[0].default_value=(.38,.50,.57,1)
    world.node_tree.nodes['Background'].inputs[1].default_value=.65
    for name, direction, energy, angle in [('掠射主光',(1,-1.4,2),3.8,.19),('轮廓光',(-1,.3,1),1.25,.28)]:
        sun=bpy.data.lights.new(name,'SUN');sun.energy=energy;sun.angle=angle
        lamp=bpy.data.objects.new(name,sun);scene.collection.objects.link(lamp)
        lamp.rotation_euler=(-Vector(direction)).to_track_quat('-Z','Y').to_euler()
    camera=bpy.data.cameras.new('Macro')
    camera.type='ORTHO';camera.clip_start=.00001;camera.clip_end=2
    cam=bpy.data.objects.new('落地微距',camera);scene.collection.objects.link(cam);scene.camera=cam
    offset=Vector((.047,-.075,.033))
    cam.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
    hit=stats['first_floor_touch_s']
    for i, (frame, secs) in enumerate(zip(camera_xyz,t),1):
        bottom=max(0.,.04-.5*9.81*secs**2) if secs<hit else 0.
        if secs<hit:
            blend=np.clip((secs-.045)/.030,0,1)
            blend=blend*blend*(3-2*blend)
            center_z=(1-blend)*.020+blend*(bottom+.00125)
            width=(1-blend)*.082+blend*.009
        else:
            center_z=.0011
            r=np.linalg.norm(frame[:,:2],axis=1)
            width=max(.009,2.8*np.quantile(r,.98))
        cam.location=Vector((0,0,center_z))+offset;camera.ortho_scale=width
        cam.keyframe_insert(data_path='location',frame=i)
        camera.keyframe_insert(data_path='ortho_scale',frame=i)
    scene.render.engine='CYCLES'
    scene.cycles.samples=8 if surface_folder is not None else 5
    scene.cycles.use_denoising=True
    scene.cycles.max_bounces=3
    scene.render.resolution_x,scene.render.resolution_y=672,398
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.fps=24
    scene.render.filepath='//blender_frames/'
    scene.frame_start=1;scene.frame_end=len(t);scene.frame_set(1)
    for name, idx in [('释放',0),('首次触地',np.searchsorted(t,hit)),('触地后 2 ms',np.searchsorted(t,hit+.002)),('触地后 10 ms',np.searchsorted(t,hit+.010))]:
        scene.timeline_markers.new(name,frame=int(idx)+1)
    scene['physical_time_s']=t.tolist()
    bpy.context.view_layer.objects.active=obj
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()),compress=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[sys.argv.index('--')+1:]))
