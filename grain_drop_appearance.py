"""Bake one labelled material mesh. Each face and vertex follows a specific simulated grain."""
from pathlib import Path

import bpy
import numpy as np


def cell_material():
    mat=bpy.data.materials.new('松雪 · 冰粒表面')
    mat.diffuse_color=(.88,.92,.95,1);mat.use_nodes=True
    nodes=mat.node_tree.nodes;link=mat.node_tree.links.new
    bs=nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=.82;bs.inputs['IOR'].default_value=1.31
    bs.inputs['Specular IOR Level'].default_value=.28
    colors=nodes.new('ShaderNodeAttribute');colors.attribute_name='ice_albedo'
    diagnostic=nodes.new('ShaderNodeAttribute');diagnostic.attribute_name='id_color'
    toggle=nodes.new('ShaderNodeValue');toggle.name='粒子编号着色';toggle.label='原色 0 · ID 1';toggle.outputs[0].default_value=0
    mix=nodes.new('ShaderNodeMixRGB')
    link(toggle.outputs[0],mix.inputs[0]);link(colors.outputs['Color'],mix.inputs[1]);link(diagnostic.outputs['Color'],mix.inputs[2])
    
    coords=nodes.new('ShaderNodeTexCoord');micro=nodes.new('ShaderNodeTexNoise')
    micro.inputs['Scale'].default_value=23500.;micro.inputs['Detail'].default_value=1.4
    link(coords.outputs['Object'],micro.inputs['Vector'])
    bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.000015
    link(micro.outputs['Fac'],bump.inputs['Height']);link(bump.outputs[0],bs.inputs['Normal'])
    # Fine, low-contrast optical scattering on the broad smooth faces.
    tone=nodes.new('ShaderNodeValToRGB')
    tone.color_ramp.elements[0].position=.23;tone.color_ramp.elements[0].color=(.72,.79,.86,1)
    tone.color_ramp.elements[1].position=.73;tone.color_ramp.elements[1].color=(1.,1.,1.,1)
    link(micro.outputs['Fac'],tone.inputs[0])
    powder=nodes.new('ShaderNodeMixRGB');powder.blend_type='MULTIPLY';powder.inputs[0].default_value=.78
    link(colors.outputs['Color'],powder.inputs[1]);link(tone.outputs[0],powder.inputs[2])
    link(powder.outputs[0],mix.inputs[1]);link(mix.outputs[0],bs.inputs['Base Color'])
    return mat


def material_cells(scene,folder):
    with np.load(folder/'mesh.npz') as f:
        tri,owner,lift,time=(f[k] for k in ('faces','owner','lift','time_s'))
        first=int(f['first'])
    data=bpy.data.meshes.new('每个面和顶点对应一颗实算雪粒')
    coords=np.load(folder/f'{first:04d}.npy')
    data.vertices.add(len(coords));data.vertices.foreach_set('co',coords.ravel())
    data.loops.add(tri.size);data.loops.foreach_set('vertex_index',tri.ravel())
    data.polygons.add(len(tri));data.polygons.foreach_set('loop_start',np.arange(0,tri.size,3,dtype='i'))
    data.polygons.foreach_set('use_smooth',np.zeros(len(tri),dtype=bool))
    data.update(calc_edges=True)
    ids=data.attributes.new('grain_id','INT','POINT');ids.data.foreach_set('value',owner)
    faces=data.attributes.new('face_grain_id','INT','FACE');faces.data.foreach_set('value',owner[tri[:,0]])
    rng=np.random.default_rng(891);n=int(owner.max()+1)
    colors=np.ones((n,4),'f');colors[:,:3]=rng.uniform(.995,1.004,(n,1))*[.86,.90,.94]
    grain_color=np.ones((n,4),'f');grain_color[:,:3]=rng.uniform(.09,.78,(n,3))
    for name,palette in [('ice_albedo',colors),('id_color',grain_color)]:
        a=data.color_attributes.new(name,'FLOAT_COLOR','POINT')
        a.data.foreach_set('color',palette[owner].ravel())
    material=cell_material();data.materials.append(material)
    obj=bpy.data.objects.new(f'松雪 · {n} 颗材料粒',data);scene.collection.objects.link(obj)
    obj.shape_key_add(name='模具内的材料粒',from_mix=False)
    keys=data.shape_keys;keys.use_relative=False;keys.key_blocks[0].interpolation='KEY_LINEAR'
    keys.eval_time=0;keys.keyframe_insert(data_path='eval_time',frame=1)
    for i in range(first,len(time)):
        key=keys.key_blocks[0] if i==first else obj.shape_key_add(name=f'采样 {i+1}',from_mix=False)
        if i>first:
            key.data.foreach_set('co',np.load(folder/f'{i:04d}.npy').ravel());key.interpolation='KEY_LINEAR'
        keys.eval_time=key.frame;keys.keyframe_insert(data_path='eval_time',frame=i+1)
    for j in range(first+1):
        obj.location.z=lift[j];obj.keyframe_insert(data_path='location',frame=j+1)
    from grain_microrelief import add_relief
    add_relief(obj,coords,tri)
    return obj
