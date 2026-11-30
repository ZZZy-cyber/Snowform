"""Neutral studio surfaces. Diffuse colors are scene-linear, roughness is perceptual."""
TABLE = (.42, .40, 1.48)  # diffuse reflectance, roughness, dielectric IOR
WALL = (.28, .94, 1.45)
FLOOR = (.18, .90, 1.45)
FLOOR_Z = -.72
WALL_Y = 1.65

def apply():
    import bpy
    from studio import point
    scene=bpy.context.scene
    if scene.get('rectangular_room_finishes'):return
    screen=scene.objects.get('Neutral graduated background')
    if screen:screen.hide_render=True
    def finish(material, spec, specular):
        material.use_nodes = True
        tree=material.node_tree
        bs=tree.nodes.get('Principled BSDF')
        a,r,n=spec
        for name,value in [('Base Color',(a,a,a,1)),('Roughness',r),('IOR',n),('Specular IOR Level',specular)]:
            for link in list(bs.inputs[name].links):tree.links.remove(link)
            bs.inputs[name].default_value=value
        return bs
    def matte(name,spec):
        mat=bpy.data.materials.get(name) or bpy.data.materials.new(name)
        finish(mat,spec,.16)
        return mat
    slab=next(x for x in bpy.context.scene.objects if x.name.startswith('Honed limestone'))
    mat=slab.data.materials[0];bs=finish(mat,TABLE,.5);tree=mat.node_tree
    tex=next(n for n in tree.nodes if n.type=='TEX_NOISE')
    bump=next(n for n in tree.nodes if n.type=='BUMP')
    coord=tree.nodes.new('ShaderNodeTexCoord');tree.links.new(coord.outputs['Object'],tex.inputs[0])
    tex.inputs['Scale'].default_value=1550
    bump.inputs['Distance'].default_value=.00004;bump.inputs['Strength'].default_value=.13
    rng=tree.nodes.new('ShaderNodeMapRange')
    rng.inputs['To Min'].default_value=.34;rng.inputs['To Max'].default_value=.46
    tree.links.new(tex.outputs['Fac'],rng.inputs['Value']);tree.links.new(rng.outputs[0],bs.inputs['Roughness'])
    floor=next(x for x in bpy.context.scene.objects if x.type=='MESH' and x.data.materials and x.data.materials[0] and x.data.materials[0].name.startswith('Neutral sweep'))
    floor.location.z=FLOOR_Z;floor.data.materials[0]=matte('Matte studio floor',FLOOR)
    def box(name,loc,dimensions,material):
        bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
        ob=bpy.context.object;ob.name=name;ob.dimensions=dimensions;ob.data.materials.append(material)
    wall=matte('Matte studio wall',WALL)
    for side in (-1,1):
        box('Backdrop wall',(0,side*(WALL_Y+.015),.78),(6,.03,3.),wall)
    box('Recessed table support',(0,0,(FLOOR_Z-.018)/2),(.43,.34,-FLOOR_Z-.018),matte('Matte table base',FLOOR))
    for sign in (-1,1):
        bpy.ops.object.light_add(type='AREA',location=(.30,sign*.36,.58))
        light=bpy.context.object;light.name='Backdrop wash';light.data.shape='DISK'
        light.data.size=.95;light.data.energy=30.;point(light,(0,sign*WALL_Y,.15))
    scene['rectangular_room_finishes']=True
