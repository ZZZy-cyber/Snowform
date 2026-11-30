"""Render numbered Cycles frames. E.g. python render.py sim.npz frames 0:300."""
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from character import CUT, smooth
from settings import DEFAULT_CONFIG, Terrain, load_settings
from motion_cache import load_motion

def mpm_volume_field(points, volume, pitch, *, transverse_spacing=None):
    """Splat current bulk volumes. A packed, uniform interior has occupancy one."""
    spacing = np.cbrt(np.median(volume))
    sigma = max(.55, .58 * spacing / pitch)
    if transverse_spacing is not None:
        sigma = np.array([sigma, max(sigma, .65 * transverse_spacing / pitch), sigma])
    # Pad the trilinear stencil plus the Gaussian filter so edge splats are complete.
    pad = (2 + np.ceil(3 * sigma)) * pitch
    origin = np.floor((points.min(axis=0) - pad) / pitch) * pitch
    shape = np.ceil((points.max(axis=0) + pad - origin) / pitch).astype(int) + 1
    occupancy = np.zeros(shape, dtype=np.float32)
    cell = (points - origin) / pitch
    base = np.floor(cell).astype(int)
    fraction = cell - base
    voxel_volumes = volume / pitch**3
    for offset in np.ndindex(2, 2, 2):
        idx = base + offset
        weights = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
        np.add.at(occupancy, tuple(idx.T), weights * voxel_volumes)
    field = gaussian_filter(occupancy, sigma, mode='constant', truncate=3.)
    return field, origin


def clump_field(centers,radii,weight,pitch):
    # Deposit the same free clumps into a density volume. The isosurface bridges
    # contacting grains to give a compact slab and a continuous settled snowbank.
    effective=radii*(1.-smooth(.08,.91,weight))
    take=effective>pitch*.52
    if not np.any(take): return None,None
    points=centers[take]; r=effective[take]
    pad=max(.45,3*r.max(),2*pitch)
    lo=np.floor((points.min(0)-pad)/pitch)*pitch
    dims=np.maximum(6,np.ceil((points.max(0)+pad-lo)/pitch).astype(int)+1)
    field=np.zeros(dims,dtype='f')
    cell=(points-lo)/pitch
    base=np.floor(cell).astype(int); frac=cell-base
    for amin,amax in [(.0,.047),(.047,.070),(.070,.096),(.096,.12),(.12,np.inf)]:
        sel=(r>amin)&(r<=amax)
        if not np.any(sel): continue
        avg=r[sel].mean()
        sigma=max(.62,.79*avg/pitch)
        density=np.zeros_like(field)
        # Trilinear splatting keeps slow and stationary snow temporally stable.
        for off in np.ndindex((2,2,2)):
            ix=base[sel]+off
            w=np.prod(np.where(np.asarray(off),frac[sel],1-frac[sel]),axis=1)*(r[sel]/avg)**3
            np.add.at(density,tuple(ix.T),w)
        field+=gaussian_filter(density,sigma,truncate=2.8)*(2*np.pi*sigma*sigma)**1.5
    return field,lo


def rebuild_snow_surface(obj,mat,centers,radii,weight,settings,volume=None):
    import bpy

    pitch = settings.voxel_m
    if volume is None:
        field, lo = clump_field(centers, radii, weight, pitch)
    else:
        free_volume = volume * (1 - smooth(.08, .91, weight))**3
        visible = free_volume > 0
        if not np.any(visible):
            obj.hide_render = True
            return
        field, lo = mpm_volume_field(centers[visible], free_volume[visible], pitch)
    if field is None or field.max()<=settings.surface_level:
        obj.hide_render=True
        return
    obj.hide_render=False
    verts,faces,_,_=marching_cubes(field,settings.surface_level,spacing=(pitch,)*3)
    old=obj.data
    me=bpy.data.meshes.new('Reconstructed clumps')
    me.from_pydata((verts+lo).tolist(),[],faces[:,::-1].tolist()); me.update()
    me.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    me.materials.append(mat); obj.data=me
    bpy.data.meshes.remove(old)

def projected_object(pose,t,name,editable=False):
    import bpy
    from scene import mesh_object, material

    # The front texture comes from the supplied photograph/render, including its painted light.
    # Packing the images also makes the two inspection meshes portable.
    centers=pose.targets(t)
    xyz=pose.geometry(t,centers,np.ones(len(centers)))
    faces=pose.faces
    uvs=pose.norm_uv
    if editable:
        # Weld the individual patches. Remove the walls of internal cuts; retain a
        # single closed editable shell with the reference projection on its front.
        _,first,ids=np.unique(np.column_stack((pose.uv,pose.front)),axis=0,return_index=True,return_inverse=True)
        xyz=xyz[first]; uvs=uvs[first]
        a=ids[faces]
        ext=pose.front[faces]
        front=a[np.all(ext,axis=1)]
        def outline(tris):
            edges=np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]))
            _,ind,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
            return edges[ind[counts==1]]
        border=outline(front)
        vertices,degree=np.unique(border,return_counts=True)
        # At a pixel-scale corner, two surface fans can touch at a single vertex.
        # Give each fan its own front/back pair before joining the contour.
        for vertex in vertices[degree>2]:
            incident=set(np.flatnonzero(np.any(front==vertex,axis=1)))
            first_fan=True
            while incident:
                first_triangle=incident.pop()
                fan={first_triangle}; adjacent=set(front[first_triangle])-{vertex}
                while True:
                    connected={i for i in incident if adjacent.intersection(front[i])}
                    if not connected: break
                    for i in connected: adjacent.update(set(front[i])-{vertex})
                    fan.update(connected); incident-=connected
                if not first_fan:
                    replacement=len(xyz)+1
                    xyz=np.vstack((xyz,xyz[[vertex-1,vertex]]))
                    uvs=np.vstack((uvs,uvs[[vertex-1,vertex]]))
                    block=front[list(fan)]
                    front[list(fan)]=np.where(block==vertex,replacement,block)
                first_fan=False
        ed=outline(front)
        back=front[:,::-1]-1
        wall1=np.column_stack((ed[:,1],ed[:,0],ed[:,0]-1))
        wall2=np.column_stack((ed[:,1],ed[:,0]-1,ed[:,1]-1))
        faces=np.vstack((front,back,wall1,wall2))
        all_edges=np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        multiplicity=np.unique(np.sort(all_edges,axis=1),axis=0,return_counts=True)[1]
        if np.any(multiplicity!=2):
            raise ValueError('The editable silhouette has an open or branching edge.')
    obj=mesh_object(name,xyz,faces)
    mesh=obj.data
    uv=mesh.uv_layers.new(name='Reference projection')
    uv.data.foreach_set('uv',uvs[faces.ravel()].astype('f').ravel())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    weight=mesh.attributes.new(name='bound',type='FLOAT',domain='POINT')
    weight.data.foreach_set('value',np.ones(len(xyz),np.float32))
    mat=material('Reference pigments / '+pose.name,(.82,.90,.99),grain=True)
    nodes=mat.node_tree.nodes; link=mat.node_tree.links.new
    img=nodes.new('ShaderNodeTexImage')
    img.image=bpy.data.images.load(str(pose.file),check_existing=True)
    img.image.pack()
    tex=nodes.new('ShaderNodeUVMap'); tex.uv_map=uv.name
    link(tex.outputs[0],img.inputs[0])
    attr=nodes.new('ShaderNodeAttribute'); attr.attribute_name='bound'
    emiss=nodes.new('ShaderNodeEmission'); link(img.outputs['Color'],emiss.inputs['Color'])
    mixer=nodes.new('ShaderNodeMixShader')
    link(attr.outputs['Fac'],mixer.inputs[0]); link(nodes.get('Principled BSDF').outputs[0],mixer.inputs[1])
    link(emiss.outputs[0],mixer.inputs[2]); link(mixer.outputs[0],nodes.get('Material Output').inputs[0])
    mesh.materials.append(mat)
    return obj

def save_models(args,model):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    for pose,t,offset,name in zip(model.poses,(5.5,6.78),(-1.66,1.66),('02 · 亮相','01 · 捧腹')):
        obj=projected_object(pose,t,name,editable=True)
        obj.location.x=offset-.72
        obj['reference_file']=pose.file.name
        obj['reconstruction']='Closed depth mesh with UV projection fitted to this supplied view. Reverse depth is inferred.'
        obj['shot_seconds']=t
        obj.select_set(False)
    sc=bpy.context.scene
    sc.view_settings.view_transform='Standard'; sc.view_settings.look='None'
    bpy.ops.object.camera_add(location=(0.,-11.,2.74))
    cam=bpy.context.object; sc.camera=cam; cam.data.type='ORTHO'; cam.data.ortho_scale=6.8
    cam.rotation_euler=(Vector((0.,0.,1.49))-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.select_set(False)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.region_3d.view_perspective='CAMERA'
            area.spaces.active.shading.type='MATERIAL'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()),compress=True)

def render(args):
    import bpy
    from reference_model import ReferenceModel
    from scene import make_stage, fitted_camera, surface_material

    if args.blend:
        save_models(args,ReferenceModel())
        return
    cfg=load_settings(args.config)
    model=None
    def actor_model():
        nonlocal model
        if model is None: model=ReferenceModel()
        return model
    data=load_motion(args.cache,legacy_radius=lambda:actor_model().radius)
    positions,weights=data['xyz'],data['weight']
    volumes = data.get('volume')
    fps=data['meta']['fps']
    guides=data.get('guide_xyz',positions)
    guide_weights=data.get('guide_weight',weights)
    objs=[]
    width=args.width or cfg.render.width
    samples=args.samples or cfg.render.samples
    if args.stage:
        bpy.ops.wm.open_mainfile(filepath=str(args.stage.resolve()))
        sc=bpy.context.scene
        if sc.camera is None: raise ValueError('The selected stage has no active camera')
        camera_fps=sc.render.fps/sc.render.fps_base
        sc.render.resolution_x=width; sc.render.resolution_y=round(width*9/16)
        sc.render.resolution_percentage=100; sc.cycles.samples=samples
        sc.render.image_settings.file_format='PNG'
    else:
        ground = cfg.terrain
        saved_terrain = data['meta'].get('provenance', {}).get('terrain')
        if volumes is not None and saved_terrain is not None:
            ground = Terrain(**saved_terrain)
        sc=make_stage(cfg.render,ground,width,samples)
        camera_fps=fps
    sc.render.fps=round(fps); sc.render.fps_base=sc.render.fps/fps; sc.frame_end=len(positions)
    if data['meta']['actor']:
        model=actor_model()
        if guides.shape[1]!=model.count:
            raise ValueError(f'Actor needs {model.count} guide points. Supply guide_xyz or set actor=False.')
        objs=[projected_object(p,t,p.name) for p,t in zip(model.poses,(5.5,6.78))]
    bank=bpy.data.objects.new('Reconstructed snowbank',bpy.data.meshes.new('Initial surface'))
    bpy.context.collection.objects.link(bank)
    snow_mat=surface_material(cfg.render)
    args.out.mkdir(parents=True,exist_ok=True)
    for frame in args.frames:
        dst=args.out/('%04d.png'%frame)
        if frame<0 or frame>=len(positions): raise ValueError(f'Frame {frame} outside cache')
        if args.resume and dst.exists(): continue
        t=frame/fps
        stage_frame=t*camera_fps
        sc.frame_set(1+int(stage_frame),subframe=stage_frame-int(stage_frame))
        if not args.stage: fitted_camera(sc.camera,t)
        selected=int(t>=CUT)
        for i,obj in enumerate(objs):
            obj.hide_render=(i!=selected or np.max(guide_weights[frame])<.04)
        if objs and not objs[selected].hide_render:
            obj=objs[selected]; pose=model.poses[selected]
            verts=pose.geometry(t,guides[frame],guide_weights[frame]).astype('f')
            obj.data.vertices.foreach_set('co',verts.ravel())
            w=smooth(.73,.997,guide_weights[frame])[pose.ids].astype('f')
            obj.data.attributes['bound'].data.foreach_set('value',w)
            obj.data.update()
        volume = None if volumes is None else volumes[frame]
        rebuild_snow_surface(bank,snow_mat,positions[frame],data['radius'],weights[frame],cfg.render,volume)
        temp=dst.with_name(f'.{dst.stem}.{os.getpid()}.png')
        try:
            sc.render.filepath=str(temp); bpy.ops.render.render(write_still=True)
            temp.replace(dst)
        finally:
            temp.unlink(missing_ok=True)
        print('Rendered',frame,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path); p.add_argument('out',type=Path)
    p.add_argument('sequence',help='e.g. 0:300 or 0,80,140')
    p.add_argument('--blend',type=Path)
    p.add_argument('--stage',type=Path,help='Use materials, lights and animated camera from an edited Blender scene')
    p.add_argument('--width',type=int); p.add_argument('--samples',type=int)
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--resume',action='store_true',help='Skip existing frames only for an unchanged render')
    args=p.parse_args()
    args.frames=range(*map(int,args.sequence.split(':'))) if ':' in args.sequence else map(int,args.sequence.split(','))
    render(args)
