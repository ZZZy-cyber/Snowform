"""Editable Blender scene, snow material, light rig and environment geometry."""
import math
import bpy
import numpy as np
from mathutils import Vector
from character import CUT, FPS, FRAMES, smooth, mix, unit

def mesh_object(name, vertices, faces):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(),[],faces.tolist())
    mesh.update()
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    return obj

def material(name,col,roughness=.78,grain=False,attributes=False,settings=None):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*col,1); mat.use_nodes=True
    nodes=mat.node_tree.nodes; link=mat.node_tree.links.new
    shader=nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(*col,1.)
    shader.inputs['Roughness'].default_value=roughness
    if attributes:
        attr=nodes.new('ShaderNodeVertexColor'); attr.layer_name='pigment'
        link(attr.outputs['Color'],shader.inputs['Base Color'])
    if grain:
        # World-scale microcrystals remain small even in the final close shot.
        coordinates=nodes.new('ShaderNodeTexCoord')
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=settings.micrograin_scale if settings else 112
        noise.inputs['Detail'].default_value=2
        link(coordinates.outputs['Object'],noise.inputs['Vector'])
        bump=nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value=.18
        bump.inputs['Distance'].default_value=.009
        link(noise.outputs['Fac'],bump.inputs['Height'])
        link(bump.outputs['Normal'],shader.inputs['Normal'])
        shader.inputs['Subsurface Weight'].default_value=settings.subsurface if settings else .045
        shader.inputs['Subsurface Radius'].default_value=(.045,.065,.085)
        # Tiny variations in the reflectance make the powder visible in broad highlights.
        micro=nodes.new('ShaderNodeValToRGB'); link(noise.outputs['Fac'],micro.inputs[0])
        micro.color_ramp.elements[0].position=.25; micro.color_ramp.elements[0].color=(.76,.81,.86,1)
        micro.color_ramp.elements[1].position=.73; micro.color_ramp.elements[1].color=(1.,1.,1.,1)
        tint=nodes.new('ShaderNodeMixRGB'); tint.blend_type='MULTIPLY'; tint.inputs[0].default_value=.63
        if attributes:
            link(attr.outputs['Color'],tint.inputs[1])
        else:
            tint.inputs[1].default_value=(*col,1)
        link(micro.outputs[0],tint.inputs[2]); link(tint.outputs[0],shader.inputs['Base Color'])
    return mat

def grid_mesh(name,x,y,z):
    yy,xx=np.meshgrid(y,x,indexing='ij')
    verts=np.stack((xx,yy,z(xx,yy)),axis=-1).reshape(-1,3)
    ids=np.arange(len(verts)).reshape(len(y),len(x))
    a,b,c,d=ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]
    faces=np.vstack((np.stack((a,b,c),axis=-1).reshape(-1,3),np.stack((a,c,d),axis=-1).reshape(-1,3)))
    return mesh_object(name,verts,faces),verts,faces

def ridge_height(x,y,layer):
    center=[13.5,22.5,33.][layer]
    shift=[1.,-2.,5.][layer]
    t=x+shift
    mountains=(.4+.48*np.abs(np.sin(t*.255+.64))+.22*np.abs(np.sin(t*.72-1.2))
               +.15*np.abs(np.sin(t*1.28))+.105*np.sin(t*2.5))
    crags=(.46*np.sin(t*1.54-y*.71)+.23*np.sin(y*1.87+t*1.6)+.11*np.cos(t*4.3-y*.88))
    flank=np.maximum(0.,1-np.abs(y-center-.73*np.sin(t*.61))/(3.5+layer))
    peak=[1.24,2.85,3.96][layer]*mountains
    return -.8+flank*(peak+crags*.28)

def pine_forest(ground):
    rng=np.random.default_rng(15)
    vertices=[]; triangles=[]; mats=[]
    for _ in range(195):
        x=rng.uniform(-17,16); y=rng.uniform(6.2,15.)
        if abs(x)<4 and y<8: continue
        base=ground.height(x,y)-.07
        h=rng.uniform(.37,1.48)*(.75+.35*np.cos(x*.4))
        for k in range(4):
            z=base+h*(.02+k*.17)
            r=h*(.155-.024*k)
            n=9
            phi=rng.uniform(0,np.pi)
            a=phi+np.arange(n)*2*np.pi/n
            rad=r*rng.uniform(.76,1.18,n)
            ring=np.column_stack((x+rad*np.cos(a),y+rad*np.sin(a),z+rng.uniform(-.045,.035,n)))
            shoulder=ring.copy(); shoulder[:,:2]=[x,y]+(ring[:,:2]-[x,y])*.70
            shoulder[:,2]+=h*.13
            start=len(vertices); vertices.extend(ring); vertices.extend(shoulder)
            vertices.append([x,y,z+h*.48])
            for i in range(n):
                j=(i+1)%n
                triangles.extend([[start+i,start+j,start+n+j],[start+i,start+n+j,start+n+i],
                                  [start+n+i,start+n+j,start+2*n]])
                mats.extend([0,0,1 if rng.random()<.84 else 0])
    ob=mesh_object('Fir line',np.array(vertices),np.array(triangles))
    for name,col in [('Blue fir',(.092,.182,.222)),('Snow-laden branch',(.42,.59,.65))]:
        ob.data.materials.append(material(name,col))
    ob.data.polygons.foreach_set('material_index',np.asarray(mats,np.int32))

def lighting(settings):
    world=bpy.data.worlds.new('Winter skylight')
    bpy.context.scene.world=world; world.use_nodes=True
    tree=world.node_tree; nodes=tree.nodes; link=tree.links.new
    sky=nodes.get('Background'); sky.inputs[0].default_value=(.54,.71,1.,1)
    sky.inputs[1].default_value=settings.sky_energy
    # For camera rays the low winter sky shifts from rose at the horizon to blue.
    coord=nodes.new('ShaderNodeTexCoord')
    sep=nodes.new('ShaderNodeSeparateXYZ'); link(coord.outputs['Generated'],sep.inputs[0])
    ramp=nodes.new('ShaderNodeValToRGB'); link(sep.outputs['Z'],ramp.inputs[0])
    r=ramp.color_ramp
    r.elements[0].position=0; r.elements[0].color=(.96,.71,.60,1)
    r.elements[1].position=.38; r.elements[1].color=(.28,.51,.77,1)
    camera_sky=nodes.new('ShaderNodeBackground'); link(ramp.outputs[0],camera_sky.inputs[0])
    camera_sky.inputs[1].default_value=.93
    lightpath=nodes.new('ShaderNodeLightPath'); mixer=nodes.new('ShaderNodeMixShader')
    link(lightpath.outputs['Is Camera Ray'],mixer.inputs[0]); link(sky.outputs[0],mixer.inputs[1])
    link(camera_sky.outputs[0],mixer.inputs[2]); link(mixer.outputs[0],nodes.get('World Output').inputs[0])
    bpy.ops.object.light_add(type='SUN',location=(4,3,6))
    sun=bpy.context.object; sun.name='Apricot evening sun'; sun.data.energy=settings.sun_energy
    sun.data.color=(1,.83,.62); sun.data.angle=math.radians(7)
    sun.rotation_euler=Vector((-3,-2,-3.6)).to_track_quat('-Z','Y').to_euler()
    bpy.ops.object.light_add(type='AREA',location=(-3,-5,5))
    fill=bpy.context.object; fill.name='Sky bounce'; fill.data.energy=210
    fill.data.shape='DISK'; fill.data.size=5
    fill.rotation_euler=(Vector((0,0,1))-fill.location).to_track_quat('-Z','Y').to_euler()

def make_stage(settings,ground_shape,width,samples,*,bed_breaks=()):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.render.engine='CYCLES'; sc.cycles.device='CPU'
    sc.cycles.samples=samples; sc.cycles.use_denoising=settings.denoise
    sc.cycles.max_bounces=settings.max_bounces; sc.cycles.diffuse_bounces=2; sc.cycles.glossy_bounces=1
    sc.render.threads_mode='FIXED'; sc.render.threads=8
    sc.render.resolution_x=width; sc.render.resolution_y=round(width*9/16)
    sc.render.resolution_percentage=100; sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'; sc.render.image_settings.compression=12
    sc.render.use_persistent_data=True
    sc.view_settings.view_transform='Standard'; sc.view_settings.look='None'
    sc.render.fps=FPS; sc.frame_end=FRAMES
    ground_x = np.unique(np.r_[np.linspace(-29,29,151), bed_breaks])
    ground,_,_=grid_mesh('Wind-packed snow',ground_x,np.linspace(-20,46,110),ground_shape.height)
    ground.data.materials.append(material('Glacial snow',settings.ground_color,settings.snow_roughness,grain=True,settings=settings))
    ground.data.polygons.foreach_set('use_smooth',np.ones(len(ground.data.polygons),bool))
    for i,(a,b) in enumerate([(8,19),(16,29),(25,41)]):
        obj,v,f=grid_mesh('Distant ridge '+str(i),np.linspace(-41,41,199),np.linspace(a,b,24),
                          lambda x,y:ridge_height(x,y,i))
        # Patches of rock follow the slope and elevation of the mesh.
        normals=unit(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]))
        center=v[f].mean(axis=1)
        stripe=.12*np.sin(center[:,0]*2.-center[:,2]*2.7)
        # Atmospheric perspective softens the jagged shading boundary of the far ridge.
        vi=f.ravel()
        tilt=np.repeat(np.clip((normals[:,2]+stripe-.44)/.44,0.,1.),3)
        by_vertex=np.bincount(vi,weights=tilt,minlength=len(v))/np.maximum(1,np.bincount(vi,minlength=len(v)))
        c1=mix([.18,.265,.34],[.54,.63,.73],.45+.15*i)
        c2=mix([.72,.82,.89],[.66,.72,.77],.36+.18*i)
        rgb=mix(c1,c2,by_vertex[:,None])
        attr=obj.data.color_attributes.new(name='pigment',type='FLOAT_COLOR',domain='POINT')
        attr.data.foreach_set('color',np.column_stack((rgb,np.ones(len(v)))).astype('f').ravel())
        obj.data.materials.append(material('Alpine haze '+str(i),(.59,.70,.76),attributes=True))
        obj.data.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    pine_forest(ground_shape); lighting(settings)
    bpy.ops.object.camera_add()
    sc.camera=bpy.context.object; sc.camera.name='Valley camera'
    sc.camera.data.dof.use_dof=True; sc.camera.data.dof.focus_distance=11.1; sc.camera.data.dof.aperture_fstop=1.7
    return sc

def create_series_alpine(slope, toe, refined, width=1280, samples=24):
    """Perspective replay of the measured slope in the project's existing alpine stage."""
    from settings import Terrain, load_settings

    config = load_settings()
    class ValleyBed(Terrain):
        def height(self, x, y):
            # Outside the instrumented strip the infinite chute tapers into the
            # staged valley. Forest roots use precisely the same height function.
            offset = abs(y)
            ramp = self.slope * np.maximum(self.toe_x-x, 0.)
            # The measured surface starts at x=-2.43 m. Round off the distant
            # uphill continuation beyond a 2.4 m horizontal run from the toe.
            beyond = np.maximum(self.toe_x - 2.4 - x, 0.)
            shoulder = self.slope * (beyond + .36 * np.expm1(-beyond/.36))
            flank = smooth(2., 8., offset)
            return super().height(x, y) - flank*ramp - (1.-flank)*shoulder

    ground_shape = ValleyBed(slope, toe, 0., config.terrain.distant_drift_m, 0.)
    sc = make_stage(config.render, ground_shape, width, samples, bed_breaks=(toe,))
    cam = sc.camera
    cam.location = (.65,-3.70,1.03)
    target = Vector((-.84,0,.80))
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.sensor_width = 36.
    cam.data.lens = 35.
    cam.data.clip_start = .025
    cam.data.clip_end = 110.
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (target-cam.location).length
    cam.data.dof.aperture_fstop = 5.6
    if not refined:
        return sc

    from snow_materials import configure_series_snow
    bed = bpy.data.objects['Wind-packed snow']
    mat = bed.data.materials[0]
    xyz = np.empty(3*len(bed.data.vertices), dtype='f')
    bed.data.vertices.foreach_get('co', xyz)
    reference = bed.data.attributes.new('reference_m','FLOAT_VECTOR','POINT')
    reference.data.foreach_set('vector', xyz)
    update = configure_series_snow(mat, 'slope', 1.)
    m_per_px = cam.data.dof.focus_distance * cam.data.sensor_width / (cam.data.lens * width)
    update(m_per_px)
    # On the large stationary terrain a two-metre scan visibly repeats. Bend only
    # its lookup coordinates, leaving the measured bed and its silhouette fixed.
    nodes=mat.node_tree.nodes
    ref=next(n for n in nodes if n.type=='ATTRIBUTE' and n.attribute_name=='reference_m')
    tile=next(n for n in nodes if n.type=='VECT_MATH' and n.operation=='SCALE')
    warp=nodes.new('ShaderNodeTexNoise');warp.label='静态雪地纹理变化 · 米'
    warp.inputs['Scale'].default_value=.34;warp.inputs['Detail'].default_value=1.
    mat.node_tree.links.new(ref.outputs['Vector'],warp.inputs['Vector'])
    drift=nodes.new('ShaderNodeVectorMath');drift.operation='SCALE';drift.inputs['Scale'].default_value=.62
    mat.node_tree.links.new(warp.outputs['Color'],drift.inputs[0])
    warped=nodes.new('ShaderNodeVectorMath');warped.operation='ADD'
    mat.node_tree.links.new(ref.outputs['Vector'],warped.inputs[0])
    mat.node_tree.links.new(drift.outputs[0],warped.inputs[1])
    mat.node_tree.links.new(warped.outputs['Vector'],tile.inputs[0])
    # The aged wind-packed base has shallower optical relief than the moving slab.
    for n in mat.node_tree.nodes:
        if n.type == 'BUMP':
            n.inputs['Distance'].default_value *= .47
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    albedo = shader.inputs['Base Color']
    tone = mat.node_tree.nodes.new('ShaderNodeMixRGB')
    tone.label = '冷色压实底雪'
    tone.blend_type = 'MULTIPLY'
    tone.inputs[0].default_value = .75
    tone.inputs[2].default_value = (.77,.86,.96,1.)
    mat.node_tree.links.new(albedo.links[0].from_socket, tone.inputs[1])
    mat.node_tree.links.new(tone.outputs[0], albedo)

    # Cool sky illumination and low sun reveal the contact at the downhill edge.
    sun = bpy.data.objects['Apricot evening sun']
    sun.data.energy = 2.7
    sun.data.color = (1., .89, .73)
    sun.data.angle = math.radians(2.8)
    sun.rotation_euler = Vector((.46,1.12,-.92)).to_track_quat('-Z','Y').to_euler()
    fill = bpy.data.objects['Sky bounce']
    fill.data.energy = 90.
    fill.data.color = (.77,.88,1.)
    sky = sc.world.node_tree.nodes['Background']
    sky.inputs[0].default_value = (.51,.69,.96,1.)
    sky.inputs[1].default_value = .36
    ramp = next(n for n in sc.world.node_tree.nodes if n.type=='VALTORGB').color_ramp
    ramp.elements[0].color = (.92,.78,.66,1.)
    ramp.elements[1].color = (.32,.52,.83,1.)

    # Single-scattering aerial perspective for the distant ridges and fir line.
    # T=exp(-sigma*d). Keep these camera-only optical changes out of indirect light.
    distant = [bpy.data.objects['Fir line']] + [bpy.data.objects['Distant ridge '+str(i)] for i in range(3)]
    for obj in distant:
        for far_mat in obj.data.materials:
            tree = far_mat.node_tree
            add, link = tree.nodes.new, tree.links.new
            surface = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface']
            original = surface.links[0].from_socket
            camera = add('ShaderNodeCameraData')
            density = add('ShaderNodeMath')
            density.operation = 'MULTIPLY'
            density.inputs[1].default_value = -.009
            link(camera.outputs['View Distance'], density.inputs[0])
            transmittance = add('ShaderNodeMath')
            transmittance.operation = 'EXPONENT'
            link(density.outputs[0], transmittance.inputs[0])
            haze = add('ShaderNodeEmission')
            haze.inputs['Color'].default_value = (.69,.77,.87,1.)
            mixed = add('ShaderNodeMixShader')
            link(transmittance.outputs[0], mixed.inputs[0])
            link(haze.outputs[0], mixed.inputs[1])
            link(original, mixed.inputs[2])
            visible = add('ShaderNodeMixShader')
            link(add('ShaderNodeLightPath').outputs['Is Camera Ray'], visible.inputs[0])
            link(original, visible.inputs[1])
            link(mixed.outputs[0], visible.inputs[2])
            link(visible.outputs[0], surface)
    return sc


def fitted_camera(cam,t):
    approach=smooth(.50,4.6,t)
    cx=mix(-2.88,.72,approach)
    scale=mix(10.0,6.72,approach)
    z=mix(1.64,1.49,approach)
    if t>=CUT:
        # Cut to the other supplied view as the extended arm reaches the abdomen.
        scale=7.02
        z=1.49
    z-=.57*smooth(10.16,11.96,t)
    center=np.array([cx,0.,z])
    cam.location=center+np.array([0.,-11.,1.25])
    cam.rotation_euler=(Vector(center)-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.type='PERSP'
    cam.data.lens=36.*np.hypot(11.,1.25)/scale
    cam.data.dof.aperture_fstop=3.3

def surface_material(settings):
    existing=bpy.data.materials.get('Fresh avalanche snow')
    if existing is not None: return existing
    return material('Fresh avalanche snow',settings.snow_color,settings.snow_roughness,
                    grain=True,settings=settings)

def save_stage(path,cfg):
    sc=make_stage(cfg.render,cfg.terrain,cfg.render.width,cfg.render.samples)
    surface_material(cfg.render).use_fake_user=True
    for f in range(FRAMES):
        fitted_camera(sc.camera,f/FPS)
        sc.camera.keyframe_insert(data_path='location',frame=f+1)
        sc.camera.keyframe_insert(data_path='rotation_euler',frame=f+1)
        sc.camera.data.keyframe_insert(data_path='lens',frame=f+1)
    sc.frame_set(133)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.region_3d.view_perspective='CAMERA'
            area.spaces.active.shading.color_type='MATERIAL'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()),compress=True)

if __name__=='__main__':
    from argparse import ArgumentParser
    from pathlib import Path
    from settings import DEFAULT_CONFIG,load_settings
    parser=ArgumentParser(description='Export the editable Cycles stage with its lighting, snow material and camera.')
    parser.add_argument('output',type=Path); parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    args=parser.parse_args()
    save_stage(args.output,load_settings(args.config))
