"""Update the editable studio from one manifold-split material state and measured irradiance."""
from pathlib import Path
import sys, argparse, math, os
import bpy,numpy as np
from mathutils import Vector,Matrix
SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
from scene import glass
from spectral_caustics import OUT,coefficients,GLASS,WATER,ICE,STONE,color_weights,day
from studio import point
from device import configure

def mesh_object(name,v,f,mats,material_ids,smooth):
    mesh=bpy.data.meshes.new(name)
    mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',np.asarray(v,dtype='f').ravel())
    mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',np.asarray(f,dtype='i').ravel())
    mesh.polygons.add(len(f));mesh.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype='i'))
    for mat in mats:mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index',np.asarray(material_ids,dtype='i'))
    mesh.polygons.foreach_set('use_smooth',np.asarray(smooth,dtype=bool))
    mesh.update(calc_edges=True);obj=bpy.data.objects.new(name,mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj

def setup():
    scene=bpy.context.scene
    configure(scene)
    if os.environ.get('FROZEN_PRISM_LIGHT')=='ice':
        from configuration import CHIPPED
        if not CHIPPED:raise ValueError('select the chipped specimen for the ice-focused optics')
        from mathutils import Euler
        sun=next(o for o in scene.objects if o.type=='LIGHT' and o.data.type=='SUN')
        sun.rotation_euler=Euler((0,math.radians(53),math.pi))
        # Match the clear slit used by the forward source. The boards attenuate daylight outside it.
        for o in scene.objects:
            if o.name.startswith('Off-camera daylight aperture'):
                for v in o.data.vertices:
                    v.co.x=-.135
                    if abs(v.co.y-(-.024-.105/2))<1e-5:v.co.y=-.020
                    elif abs(v.co.y-(-.024+.105/2))<1e-5:v.co.y=.020
                    if abs(v.co.z-.172)<.001:v.co.z+=.026
    if os.getenv('PRISM_TANK_INNER_X')=='.27':
        from studio_finishes import apply
        apply()
        for o in scene.objects:
            if o.name.startswith('Off-camera daylight aperture'):
                for v in o.data.vertices:
                    v.co.x=-.175
                    if abs(abs(v.co.y)-.020)<1e-5:v.co.y=.043+np.sign(v.co.y)*.013
                    if abs(v.co.z-.198)<.001:v.co.z=.18+.04/np.tan(np.deg2rad(53.))+np.sign(v.co.z-.198)*.000325
    ice=next(x for x in scene.objects if x.name.startswith('Ice •'))
    bubbles=next(x for x in scene.objects if x.name.startswith('Enclosed air'))
    bubbles.parent=None
    for obj in list(scene.objects):
        if obj==ice or obj.name.startswith(('Tank •','Free surface •')):bpy.data.objects.remove(obj,do_unlink=True)
    iors=coefficients(550)[0]
    pairs=[(GLASS,0),(GLASS,WATER),(WATER,0),(ICE,0),(ICE,WATER)]
    mats=[glass(f'{a} inside, {b} outside',float(iors[a]),float(iors[b])) for a,b in pairs]
    return bubbles,pairs,mats

def configure_receiver():
    stone=next(x for x in bpy.context.scene.objects if x.name.startswith('Honed limestone'))
    mat=stone.data.materials[0];nodes=mat.node_tree.nodes;links=mat.node_tree.links
    coords=nodes.new('ShaderNodeTexCoord');tex=nodes.new('ShaderNodeTexImage')
    links.new(coords.outputs['Generated'],tex.inputs['Vector']);tex.extension='CLIP'
    bs=nodes.get('Principled BSDF')
    bs.inputs['Emission Strength'].default_value=0
    return tex

def apply_frame(state,tex,caustic,rig,frame,clay=False,exposure=0,scratched=True):
    from scratches import optical_surface
    if scratched:state=optical_surface(state)
    scene=bpy.context.scene;scene.view_settings.exposure=exposure
    bubbles,pairs,mats=rig
    v,f,mi,mo=[state[k] for k in ('v','f','inside','outside')]
    ids=np.zeros(len(f),'i')
    for j,(a,b) in enumerate(pairs):ids[(mi==a)&(mo==b)]=j
    smooth=(mi==WATER)|(mi==ICE)
    n=int(state.get('shaving_triangle_count',0))
    if n:
        end=len(smooth)-int(state.get('spray_triangle_count',0));smooth[end-n:end]=False
    obj=mesh_object('Shared optical interfaces',v,f,mats,ids,smooth)
    bubbles.matrix_world=Matrix.Translation(Vector(state['center']))@Matrix(state['rotation']).to_4x4()
    if 'bubble_active' in state:
        # The source mesh contains the same fixed count of faces per material-space pocket.
        flags=np.repeat(~state['bubble_active'],len(bubbles.data.polygons)//len(state['bubble_active']))
        if np.any(flags):
            import bmesh
            bm=bmesh.new();bm.from_mesh(bubbles.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm,geom=[bm.faces[int(i)] for i in np.flatnonzero(flags)],context='FACES')
            compact=bubbles.data.copy();bm.to_mesh(compact);bm.free();bubbles.data=compact
    if caustic is not None:
        with np.load(caustic) as c:
            wl=c['wavelength_nm'];pdf=np.interp(wl,*day.T);pdf[[0,-1]]*=.5;pdf/=sum(pdf)
            # Normalize D65 white to Cycles unit sun RGB, then apply receiver albedo / pi.
            rgb=c['linear_rgb']/(pdf@color_weights(wl))*2.1*np.array([.42,.42,.40])/np.pi
        height,width=rgb.shape[:2]
        image=bpy.data.images.new('Computed incident sunlight',width,height,float_buffer=True,alpha=True)
        image.colorspace_settings.name='Non-Color'
        image.pixels.foreach_set(np.concatenate((rgb,np.ones((height,width,1))),axis=2).astype('f').ravel())
        if os.environ.get('PRISM_TRANSIENT_TEXTURES')=='1':
            image.update()
        else:
            image.pack()
        tex.image=image
        bs=tex.id_data.nodes.get('Principled BSDF')
        tex.id_data.links.new(tex.outputs['Color'],bs.inputs['Emission Color'])
        bs.inputs['Emission Strength'].default_value=1
        scene.cycles.caustics_refractive=False;scene.cycles.caustics_reflective=False
    cam=scene.camera
    if 241<=frame<=390:
        center=state['center'];target=center+np.array([0,0,.002]);cam.data.lens=76
        cam.location=target+np.array([.115,-.242,.066]);point(cam,target)
    elif frame>390:
        ang=math.radians(-54+10*(frame-391)/59)
        cam.location=(.87*math.cos(ang),.87*math.sin(ang),.37);cam.data.lens=57;point(cam,(0,0,.105))
    if os.environ.get('PRISM_LIGHT_CACHE') in ('edge_light','render_light') and 241<=frame<=390:
        r=state['rotation'];center=state['center'];target=center+r@np.array([.005,-.006,.006])
        cam.location=target+r@np.array([-.105,-.215,.126]);cam.data.lens=76;point(cam,target)
    if os.environ.get('FROZEN_PRISM_LIGHT')=='ice' and 151<=frame<=240:
        a=(frame-150)/90;a=a*a*(3-2*a)
        cam.location=(1-a)*np.array([.55,-.90,.42])+a*np.array([.13,-.24,.47])
        cam.data.lens=64;point(cam,(1-a)*np.array([0,0,.106])+a*np.array([.020,0,.066]))
    if os.environ.get('FROZEN_PRISM_LIGHT')=='ice' and frame>390:
        # Elevated camera looks through the free surface onto the moving ice's footprint.
        t=(frame-391)/59;target=np.array([.041,.002,.047])
        cam.location=target+np.array([.055-.04*t,-.132,.306]);cam.data.lens=60
        point(cam,target)
    if clay:
        # Keep glass transparent in the physics inspection view; clay shows the water and ice.
        for j,mat in enumerate(mats):
            if pairs[j][0] not in (ICE,WATER):continue
            node=mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
            node.inputs['Base Color'].default_value=(.83,.82,.79,1) if pairs[j][0]==ICE else (.41,.53,.58,1)
            mat.node_tree.links.new(node.outputs[0],mat.node_tree.nodes.get('Material Output').inputs[0])
    return obj

def render(path,scale,samples,hdr=False):
    s=bpy.context.scene
    s.render.resolution_x=1920;s.render.resolution_y=1080;s.render.resolution_percentage=scale
    s.cycles.samples=samples;s.cycles.use_adaptive_sampling=True
    s.render.image_settings.file_format='OPEN_EXR' if hdr else 'PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='16' if hdr else '8'
    if hdr:s.render.image_settings.exr_codec='ZIP'
    s.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('geometry',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--caustic',type=Path);p.add_argument('--frame',type=int,default=100);p.add_argument('--scale',type=int,default=50)
    p.add_argument('--no-pockets',action='store_true');p.add_argument('--samples',type=int,default=32);p.add_argument('--clay',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    rig=setup();tex=configure_receiver()
    apply_frame(np.load(a.geometry),tex,a.caustic,rig,a.frame,a.clay)
    rig[0].hide_render=a.no_pockets
    render(a.out,a.scale,a.samples,a.out.suffix=='.exr')
