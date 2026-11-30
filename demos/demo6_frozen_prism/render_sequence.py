"""Batch Cycles rendering using relative cache paths and a single persistent studio."""
import argparse,csv,sys,time,json,shutil,os
from pathlib import Path
import bpy,numpy as np
SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
from frame_scene import OUT,setup,apply_frame,configure_receiver,render
def batch(timeline,out,frames,scale,samples,hdr,wait=False):
    rows=list(csv.DictReader(timeline.open()));out.mkdir(exist_ok=True,parents=True)
    rig=setup();pockets=rig[0];original=pockets.data;original.use_fake_user=True
    tex=configure_receiver();scene=bpy.context.scene;scene.render.use_persistent_data=True
    suffix='.exr' if hdr else '.png'
    with (out/'timings.csv').open('a') as log:
        for frame in frames:
            path=out/(f'{frame:04d}'+suffix)
            if path.exists() and (not hdr or path.with_suffix('.png').exists()):continue
            if 2<=frame<=60 and (out/('0001'+suffix)).exists():
                shutil.copyfile(out/('0001'+suffix),path)
                if hdr:shutil.copyfile(out/'0001.png',path.with_suffix('.png'))
                continue
            row=rows[frame-1];geo=OUT/row['geometry'];light=geo.parent.parent/os.environ.get('PRISM_LIGHT_CACHE','light')/geo.name
            if os.environ.get('PRISM_LIGHT_CACHE')=='render_light' and geo.parent.name=='edge_geometry':light=geo.parent.parent/'edge_light'/geo.name
            if wait:
                deadline=time.monotonic()+5400
                while not light.with_suffix('.json').is_file() and time.monotonic()<deadline:time.sleep(2)
            if not light.is_file():raise FileNotFoundError(light)
            start=time.monotonic()
            state=np.load(geo)
            obj=apply_frame(state,tex,light,rig,frame)
            render(path,scale,samples,hdr)
            if hdr:
                scene.render.image_settings.file_format='PNG'
                scene.render.image_settings.color_depth='8'
                bpy.data.images['Render Result'].save_render(str(path.with_suffix('.png')),scene=scene)
            state.close()
            data=obj.data;bpy.data.objects.remove(obj,do_unlink=True);bpy.data.meshes.remove(data)
            if pockets.data!=original:
                old=pockets.data;pockets.data=original;bpy.data.meshes.remove(old)
            if tex.image:
                image=tex.image;tex.image=None;bpy.data.images.remove(image)
            log.write(f'{frame},{time.monotonic()-start:.4f},{scale},{samples}\n');log.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--timeline',type=Path,default=OUT/'timeline.csv');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',default='1-450');p.add_argument('--scale',type=int,default=25);p.add_argument('--samples',type=int,default=12)
    p.add_argument('--exr',action='store_true')
    p.add_argument('--wait-caches',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);indices=[]
    for part in a.frames.split(','):
        bounds=list(map(int,part.split('-')));indices.extend(range(bounds[0],bounds[-1]+1))
    batch(a.timeline,a.out,indices,a.scale,a.samples,a.exr,a.wait_caches)
