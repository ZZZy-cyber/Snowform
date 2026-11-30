"""Low-amplitude, material-anchored geometric relief on exposed grain faces."""
import bpy
import numpy as np


def add_relief(obj, coords, tri):
    mesh=obj.data
    ext=mesh.attributes.new('as_moulded_face','BOOLEAN','FACE')
    # Small offsets reflect the submicron gap between neighboring optical cells.
    pts=coords[tri]
    normals=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-20)
    outer=np.zeros(len(tri),bool)
    for axis,(lo,hi) in enumerate(zip(coords.min(0),coords.max(0))):
        outer|=((pts[:,:,axis].min(1)>hi-.00001)|(pts[:,:,axis].max(1)<lo+.00001))&(np.abs(normals[:,axis])>.95)
    ext.data.foreach_set('value',outer)
    rest=mesh.attributes.new('rest_m','FLOAT_VECTOR','POINT');rest.data.foreach_set('vector',coords.ravel())
    tree=bpy.data.node_groups.new('颗粒表层 · 稠密浅凸起','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    add,link=tree.nodes.new,tree.links.new
    ins=add('NodeGroupInput');out=add('NodeGroupOutput')
    def field(name,t):
        n=add('GeometryNodeInputNamedAttribute');n.data_type=t;n.inputs['Name'].default_value=name
        return n.outputs['Attribute']
    sel=add('GeometryNodeSeparateGeometry');sel.domain='FACE'
    link(ins.outputs[0],sel.inputs['Geometry']);link(field('as_moulded_face','BOOLEAN'),sel.inputs['Selection'])
    sub=add('GeometryNodeSubdivideMesh');sub.inputs['Level'].default_value=4
    link(sel.outputs['Selection'],sub.inputs[0])
    uv=add('ShaderNodeCombineXYZ');position=field('rest_m','FLOAT_VECTOR')
    for k,direction in enumerate(((.70710678,-.70710678,0.),(.40824829,.40824829,-.81649658))):
        dot=add('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT'
        link(position,dot.inputs[0]);dot.inputs[1].default_value=direction;link(dot.outputs['Value'],uv.inputs[k])
    vor=add('ShaderNodeTexVoronoi');vor.voronoi_dimensions='2D';vor.feature='F1'
    vor.inputs['Scale'].default_value=1/.000073
    link(uv.outputs[0],vor.inputs['Vector'])
    def op(kind,a,b=None):
        n=add('ShaderNodeMath');n.operation=kind
        for i,val in enumerate((a,b)):
            if val is None:continue
            if isinstance(val,(float,int)):n.inputs[i].default_value=val
            else:link(val,n.inputs[i])
        return n.outputs[0]
    d=vor.outputs['Distance']
    gaussian=op('EXPONENT',op('MULTIPLY',op('MULTIPLY',d,d),-7.5))
    height=op('MULTIPLY',gaussian,14e-6)
    z=add('ShaderNodeSeparateXYZ');link(add('GeometryNodeInputPosition').outputs[0],z.inputs[0])
    height=op('MINIMUM',height,op('MAXIMUM',z.outputs['Z'],0.))
    record=add('GeometryNodeStoreNamedAttribute');record.domain='POINT';record.data_type='FLOAT'
    record.inputs['Name'].default_value='relief_m';link(sub.outputs[0],record.inputs['Geometry']);link(height,record.inputs['Value'])
    shift=add('ShaderNodeVectorMath');shift.operation='SCALE'
    link(add('GeometryNodeInputNormal').outputs[0],shift.inputs[0]);link(field('relief_m','FLOAT'),shift.inputs['Scale'])
    displaced=add('GeometryNodeSetPosition');link(record.outputs[0],displaced.inputs[0]);link(shift.outputs[0],displaced.inputs['Offset'])
    smooth=add('GeometryNodeSetShadeSmooth');smooth.domain='FACE';smooth.inputs['Shade Smooth'].default_value=True
    link(displaced.outputs[0],smooth.inputs['Geometry'])
    merged=add('GeometryNodeJoinGeometry');link(smooth.outputs[0],merged.inputs[0]);link(sel.outputs['Inverted'],merged.inputs[0])
    link(merged.outputs[0],out.inputs[0])
    obj.modifiers.new('雪面微凸起 · 14 µm 上限','NODES').node_group=tree
