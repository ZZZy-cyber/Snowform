"""Depth-tested cutaway inspection from the optical interface triangles, using Embree."""
import csv, sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
import imageio_ffmpeg as ffmpeg
from spectral_caustics import OUT,WATER,ICE

def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def camera(frame,c):
    if 241<=frame<=390:return c+[.115,-.242,.066],c+[0,0,.002],76
    if frame>390:
        a=np.radians(-54+10*(frame-391)/59)
        return np.array([.87*np.cos(a),.87*np.sin(a),.37]),np.array([0,0,.105]),57
    return np.array([.55,-.90,.42]),np.array([0,0,.106]),64
def draw(state,frame,seconds,w=640,h=360):
    eye,target,focal=camera(frame,state['center'])
    forward=unit(target-eye);right=unit(np.cross(forward,[0,0,1]));up=np.cross(right,forward)
    xx,yy=np.meshgrid((np.arange(w)+.5-w/2)*36/(focal*w),(h/2-.5-np.arange(h))*36/(focal*w))
    d=unit(forward+xx[:,:,None]*right+yy[:,:,None]*up).reshape(-1,3).astype('f')
    o=np.tile(eye,(len(d),1)).astype('f')
    background=np.array([.77,.78,.79])-.13*np.linspace(0,1,h)[:,None,None]
    color=np.broadcast_to(background,(h,w,3)).reshape(-1,3).copy()
    key=unit(np.array([-.45,-.28,.86]))
    light=[(ICE,[.92,.91,.87]),(WATER,[.56,.65,.69])]
    for kind,base in light:
        mask=state['inside']==kind
        if not mask.any():continue
        scene=EmbreeScene();mesh=TriangleMesh(scene,state['v'],state['f'][mask].astype('i'))
        hit=scene.run(o,d,output=1);ok=hit['primID']>=0
        normal=unit(hit['Ng'][ok]);view=-d[ok]
        normal=np.where((normal*view).sum(1)[:,None]<0,-normal,normal)
        ndot=np.maximum(0,normal@key)
        spec=np.maximum(0,(normal*unit(key+view)).sum(1))
        shade=np.array(base)*(.38+.61*ndot[:,None])+.16*spec[:,None]**22
        alpha=1. if kind==ICE else (.24+.46*(1-np.maximum(0,(normal*view).sum(1)))**2)[:,None]
        color[ok]=alpha*shade+(1-alpha)*color[ok]
    im=Image.fromarray((255*np.clip(color.reshape(h,w,3),0,1)).astype('uint8'));g=ImageDraw.Draw(im)
    def project(x):
        rel=x-eye;return tuple([w*.5+w*focal/36*(rel@right)/(rel@forward),h*.5-h*0-w*focal/36*(rel@up)/(rel@forward)])
    if not 241<=frame<=390:
        rim=[np.array([x,y,z]) for z in (0,.2) for x,y in [(-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1)]]
        for a,b in [(i,i//4*4+(i+1)%4) for i in range(8)]+[(i,i+4) for i in range(4)]:
            g.line([project(rim[a]),project(rim[b])],fill=(100,105,110),width=1)
    g.text((14,h-22),f'{seconds:7.3f} s',fill=(48,53,57))
    return np.asarray(im)
def encode(rows,path):
    writer=ffmpeg.write_frames(str(path),(640,360),fps=30,macro_block_size=1,codec='libx264',pix_fmt_out='yuv420p',output_params=['-crf','18'])
    writer.send(None);lastkey=None
    for row in rows:
        path=OUT/row['geometry'];frame=int(row['frame'])
        key=(path,frame if frame>390 else 0)
        if key!=lastkey:
            with np.load(path) as state:im=draw(dict(state),frame,float(row['physical_s']))
            lastkey=key
        writer.send(np.ascontiguousarray(im))
    writer.close()
if __name__=='__main__':
    rows=list(csv.DictReader((OUT/(sys.argv[1] if len(sys.argv)>1 else 'timeline.csv')).open()))
    encode(rows,OUT/(sys.argv[2] if len(sys.argv)>2 else 'Frozen_Prism_Physics.mp4'))
