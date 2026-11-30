"""Object-space normals for basal growth striae finer than the thermal grid."""
import math
import bpy


def add_striae(material,base_bump,coords):
    """Use ice growth directions as geometric bump directions, never colour or emission."""
    tree=material.node_tree
    add=tree.nodes.new
    link=tree.links.new
    group=bpy.data.node_groups.new('Basal growth · micrometre striations','ShaderNodeTree')
    group.interface.new_socket(name='Crystal position (m)',in_out='INPUT',socket_type='NodeSocketVector')
    group.interface.new_socket(name='Height',in_out='OUTPUT',socket_type='NodeSocketFloat')
    ng=group.nodes.new
    lk=group.links.new
    inp=ng('NodeGroupInput')
    out=ng('NodeGroupOutput')
    inp.location=(-990,150)
    out.location=(560,30)
    noise=ng('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=13500
    noise.inputs['Detail'].default_value=1.5
    noise.location=(-770,-550)
    lk(inp.outputs[0],noise.inputs[0])
    weights=ng('ShaderNodeAttribute')
    weights.attribute_name='growth_axis_weights'
    weights.location=(-770,-740)
    separate=ng('ShaderNodeSeparateXYZ')
    separate.location=(-520,-700)
    lk(weights.outputs['Vector'],separate.inputs[0])
    def scalar(op,a,b=None,at=(0,0)):
        n=ng('ShaderNodeMath')
        n.operation=op
        n.location=at
        for i,val in enumerate((a,b)):
            if val is None:
                continue
            if isinstance(val,(float,int)):
                n.inputs[i].default_value=val
            else:
                lk(val,n.inputs[i])
        return n.outputs[0]
    waves=[]
    for i,(angle,wavelength) in enumerate(((-15,.000014),(45,.000016),(105,.0000155))):
        y=430-i*255
        a=math.radians(angle)
        dot=ng('ShaderNodeVectorMath')
        dot.operation='DOT_PRODUCT'
        dot.location=(-770,y)
        dot.inputs[1].default_value=(-math.sin(a),math.cos(a),0)
        lk(inp.outputs[0],dot.inputs[0])
        phase=scalar('MULTIPLY',dot.outputs['Value'],2*math.pi/wavelength,(-560,y))
        phase=scalar('ADD',phase,noise.outputs['Fac'],(-370,y))
        wave=scalar('COSINE',phase,at=(-180,y))
        # Only narrow growth ledges perturb the optical normal.
        peak=scalar('MAXIMUM',wave,.18,(0,y))
        waves.append(scalar('MULTIPLY',peak,separate.outputs[i],(180,y)))
    result=scalar('ADD',waves[0],waves[1],(360,210))
    result=scalar('ADD',result,waves[2],(360,-40))
    lk(result,out.inputs[0])
    node=add('ShaderNodeGroup')
    node.node_tree=group
    node.location=(-520,-440)
    link(coords.outputs['Object'],node.inputs[0])
    final=add('ShaderNodeBump')
    final.label='Subgrid growth ledges · 0.62 µm'
    final.inputs['Distance'].default_value=.00000062
    final.inputs['Strength'].default_value=.75
    final.location=(-220,-420)
    link(node.outputs[0],final.inputs['Height'])
    link(base_bump.outputs[0],final.inputs['Normal'])
    link(final.outputs[0],tree.nodes['Principled BSDF'].inputs['Normal'])
