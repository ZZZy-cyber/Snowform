"""Create a portable Blender timeline with native USD sequence-cache and HDR image-sequence playback."""
import bpy,csv,sys,os
import numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from pxr import Usd,UsdGeom,Vt
SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
from frame_scene import setup,configure_receiver,OUT,point
from spectral_caustics import color_weights,day
import math
def build(timeline):
    rows=list(csv.DictReader(timeline.open()));scene=bpy.context.scene;rig=setup();tex=configure_receiver()
    pockets,pairs,mats=rig
    cache=OUT/'playback';cache.mkdir(exist_ok=True);exrs=cache/'irradiance';exrs.mkdir(exist_ok=True)
    stage=Usd.Stage.CreateNew(str(cache/'interfaces.usdc'));stage.SetTimeCodesPerSecond(30);stage.SetStartTimeCode(1);stage.SetEndTimeCode(450)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1)
    usd=[]
    names=['TankDry','TankWet','WaterSurface','IceDry','IceWet']
    for name in names:
        mesh=UsdGeom.Mesh.Define(stage,'/'+name);mesh.CreateSubdivisionSchemeAttr('none');usd.append(mesh)
    # Split only the pockets whose melt exposure time differs. Original UV-sphere
    # ordering was fixed in specimen cache construction.
    count=len(np.load(OUT/'specimen.npz')['axes']);retire=np.full(count,451)
    for row in rows[240:390]:
        g=np.load(OUT/row['geometry'])
        retire=np.minimum(retire,np.where(g['bubble_active'],451,int(row['frame'])))
    coords=np.array([v.co[:] for v in pockets.data.vertices]).reshape(count,-1,3)
    nvert=coords.shape[1];base_faces=[p.vertices[:] for p in pockets.data.polygons[:len(pockets.data.polygons)//count]]
    groups=[]
    for last in np.unique(retire):
        ids=np.where(retire==last)[0];verts=coords[ids].reshape(-1,3)
        data=bpy.data.meshes.new('Pore group '+str(last));faces=[tuple(k*nvert+i for i in f) for k in range(len(ids)) for f in base_faces]
        data.from_pydata(verts.tolist(),[],faces);data.materials.append(pockets.data.materials[0])
        data.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
        obj=bpy.data.objects.new(data.name,data);scene.collection.objects.link(obj);obj.rotation_mode='QUATERNION'
        for prop in ('hide_render','hide_viewport'):
            if last<=450:
                setattr(obj,prop,False);obj.keyframe_insert(prop,frame=int(last)-1)
                setattr(obj,prop,True);obj.keyframe_insert(prop,frame=int(last))
        groups.append(obj)
    bpy.data.objects.remove(pockets,do_unlink=True)
    last_geo=None;prevquat=None;source_images={}
    for row in rows:
        frame=int(row['frame']);path=OUT/row['geometry']
        if path!=last_geo or frame==60:
            g=np.load(path);mi,mo=g['inside'],g['outside'];mo=np.where(mo==5,0,mo)
            for mesh,(a,b) in zip(usd,pairs):
                tri=g['f'][(mi==a)&(mo==b)]
                ids,ff=np.unique(tri,return_inverse=True)
                pos=np.ascontiguousarray(g['v'][ids],dtype='f')
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pos),frame)
                mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(ff.ravel().astype('i')),frame)
                mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(tri),3,'i')),frame)
            center=g['center'];quat=Matrix(g['rotation']).to_quaternion()
            if prevquat is not None:quat.make_compatible(prevquat)
            for obj in groups:
                obj.location=center;obj.rotation_quaternion=quat
                obj.keyframe_insert('location',frame=frame);obj.keyframe_insert('rotation_quaternion',frame=frame)
            prevquat=quat.copy();last_geo=path
        if 241<=frame<=390:
            target=center+np.array([0,0,.002]);cam=scene.camera;cam.data.lens=76
            cam.location=target+np.array([.115,-.242,.066]);point(cam,target)
        elif frame>390:
            ang=math.radians(-54+10*(frame-391)/59);cam=scene.camera
            cam.location=(.87*math.cos(ang),.87*math.sin(ang),.37);cam.data.lens=57;point(cam,(0,0,.105))
        else:cam=scene.camera
        if os.environ.get('PRISM_LIGHT_CACHE') in ('edge_light','render_light') and 241<=frame<=390:
            r=g['rotation'];target=center+r@np.array([.005,-.006,.006])
            cam.location=target+r@np.array([-.105,-.215,.126]);cam.data.lens=76;point(cam,target)
        if os.environ.get('FROZEN_PRISM_LIGHT')=='ice' and 151<=frame<=240:
            a=(frame-150)/90;a=a*a*(3-2*a);cam.location=(1-a)*np.array([.55,-.90,.42])+a*np.array([.13,-.24,.47])
            cam.data.lens=64;point(cam,(1-a)*np.array([0,0,.106])+a*np.array([.020,0,.066]))
        if os.environ.get('FROZEN_PRISM_LIGHT')=='ice' and frame>390:
            t=(frame-391)/59;target=np.array([.041,.002,.047]);cam.location=target+np.array([.055-.04*t,-.132,.306]);cam.data.lens=60;point(cam,target)
        if frame in (1,60) or frame>=151:
            cam.keyframe_insert('location',frame=frame);cam.keyframe_insert('rotation_euler',frame=frame);cam.data.keyframe_insert('lens',frame=frame)
        dest=exrs/f'light_{frame:04}.exr'
        if path not in source_images:
            folder=os.environ.get('PRISM_LIGHT_CACHE','light')
            if folder=='render_light' and path.parent.name=='edge_geometry':folder='edge_light'
            with np.load(path.parent.parent/folder/path.name) as l:
                wl=l['wavelength_nm'];pdf=np.interp(wl,*day.T);pdf[[0,-1]]*=.5;pdf/=pdf.sum()
                rgb=l['linear_rgb']/(pdf@color_weights(wl))*2.1*np.array([.42,.42,.40])/np.pi
            h,w=rgb.shape[:2];im=bpy.data.images.new('irradiance',w,h,float_buffer=True,alpha=True)
            im.colorspace_settings.name='Non-Color'
            im.pixels.foreach_set(np.concatenate((rgb,np.ones((h,w,1))),axis=2).astype('f').ravel())
            im.file_format='OPEN_EXR';im.filepath_raw=str(dest);im.save();bpy.data.images.remove(im);source_images[path]=dest
        elif not dest.exists():os.link(source_images[path],dest)
    stage.Save();del stage
    bpy.ops.wm.usd_import(filepath=str(cache/'interfaces.usdc'))
    for name,mat in zip(names,mats):
        obj=bpy.data.objects.get(name)
        if obj is None:raise ValueError(name+' missing after USD import')
        obj.data.materials.clear();obj.data.materials.append(mat)
        if name.startswith(('Ice','Water')):obj.data.polygons.foreach_set('use_smooth',np.ones(len(obj.data.polygons),bool))
    for c in bpy.data.cache_files:c.filepath='//playback/interfaces.usdc'
    image=bpy.data.images.load(str(exrs/'light_0001.exr'));image.source='SEQUENCE';image.filepath='//playback/irradiance/light_0001.exr'
    image.colorspace_settings.name='Non-Color';tex.image=image;tex.image_user.frame_duration=450;tex.image_user.use_auto_refresh=True
    bs=tex.id_data.nodes.get('Principled BSDF');tex.id_data.links.new(tex.outputs['Color'],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=1
    scene.frame_start=1;scene.frame_end=450;scene.frame_set(1)
    scene.cycles.caustics_refractive=False;scene.cycles.caustics_reflective=False
    scene.render.resolution_x=1920;scene.render.resolution_y=1080;scene.render.resolution_percentage=100
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'Frozen_Prism_Animated.blend'),compress=True)
if __name__=='__main__':build(Path(sys.argv[-1]).resolve())
