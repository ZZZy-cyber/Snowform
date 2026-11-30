"""Native animated mesh keys, packed material-state atlas and Cycles VDB playback."""
from pathlib import Path
import sys, os, math, shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from scene import mesh,grid_faces,material,write_volume
import bpy
from mathutils import Vector

def physics_index(t,times):return float(np.interp(t,times,np.arange(len(times))))
def control(obj, path, value, frame):
    setattr(obj,path,value);obj.keyframe_insert(data_path=path,frame=frame)
def optical_atlas(snow,states,grid,frames):
    # Padded tiles keep interpolation inside the local chart, including its boundaries.
    stride=N+2;side=math.ceil(math.sqrt(len(states)));size=stride*side
    pix=np.zeros((size,size,4),'f4');pix[:,:,3]=1
    vol=DX*DX*grid['cell_depth_m'];void=vol-grid['skeleton_kg'][:,:,0]/917
    for i,q in enumerate(states):
        tile=np.stack([q['liquid_kg'][:,:,0]/(1000*void),q['ice_kg'][:,:,0]/(917*void),np.clip(q['film_mass_kg']/(1000*DX**2*.00008),0,1)],-1).transpose(1,0,2)
        a,b=(i//side)*stride,(i%side)*stride;pix[a:a+stride,b:b+stride,:3]=np.pad(tile,((1,1),(1,1),(0,0)),mode='edge')
    im=bpy.data.images.new('Porous phases · solver atlas',size,size,alpha=False,float_buffer=True);im.colorspace_settings.name='Non-Color';im.pixels.foreach_set(pix.ravel());im.file_format='OPEN_EXR';im.pack()
    nt=snow.node_tree;new=nt.nodes.new;link=nt.links.new
    def op(kind,a,b=None):
        n=new('ShaderNodeMath');n.operation=kind
        for j,v in enumerate([a,b]):
            if v is None:continue
            if isinstance(v,(int,float)):n.inputs[j].default_value=v
            else:link(v,n.inputs[j])
        return n.outputs[0]
    p=new('ShaderNodeNewGeometry');sep=new('ShaderNodeSeparateXYZ');link(p.outputs['Position'],sep.inputs[0])
    xy=[op('ADD',op('DIVIDE',sep.outputs[j],DX),N/2+1) for j in (0,1)]
    index=new('ShaderNodeValue');index.label='Physical cache index'
    for f,idx in frames:control(index.outputs[0],'default_value',idx,f)
    def sample(i):
        comb=new('ShaderNodeCombineXYZ')
        for j,tile in enumerate([op('MODULO',i,side),op('FLOOR',op('DIVIDE',i,side))]):
            link(op('DIVIDE',op('ADD',op('MULTIPLY',tile,stride),op('MINIMUM',op('MAXIMUM',xy[j],.5),stride-.5)),size),comb.inputs[j])
        tex=new('ShaderNodeTexImage');tex.image=im;tex.interpolation='Linear';link(comb.outputs[0],tex.inputs[0]);return tex.outputs[0]
    val=index.outputs[0];lo=op('FLOOR',val);mx=new('ShaderNodeMixRGB');link(op('FRACT',val),mx.inputs[0]);link(sample(lo),mx.inputs[1]);link(sample(op('MINIMUM',op('ADD',lo,1),len(states)-1)),mx.inputs[2])
    ch=new('ShaderNodeSeparateColor');link(mx.outputs[0],ch.inputs[0])
    occ=op('ADD',ch.outputs[0],ch.outputs[1]);fraction=op('SUBTRACT',1.,op('POWER',op('MAXIMUM',0.,op('SUBTRACT',1.,occ)),1.5))
    # Dry shader and its packed micro-normal/SSS survive as the unfilled interface contribution.
    out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL');orig=out.inputs['Surface'].links[0].from_socket
    b=new('ShaderNodeBsdfPrincipled');b.label='Pore-filled ice matrix';b.inputs['Base Color'].default_value=(.98,.994,1,1);b.inputs['IOR'].default_value=1.311;b.inputs['Transmission Weight'].default_value=.87;b.inputs['Roughness'].default_value=.30
    dry=nt.nodes.get('Principled BSDF')
    if dry.inputs['Normal'].links:link(dry.inputs['Normal'].links[0].from_socket,b.inputs['Normal'])
    mix=new('ShaderNodeMixShader');link(fraction,mix.inputs[0]);link(orig,mix.inputs[1]);link(b.outputs[0],mix.inputs[2]);link(mix.outputs[0],out.inputs['Surface'])

def volumes(states,times,frames,grid):
    d=np.load(OUT/'geometry/volume_reference.npz');a,z,pitch,raw=[d[k] for k in ('axis','z','pitch','core')]
    cent=np.flatnonzero(abs(a)<=max(AX));x,y=np.meshgrid(a[cent],a[cent],indexing='ij')
    ix,iy=[np.clip(np.rint((v-AX[0])/DX).astype(int),0,N-1) for v in (x,y)]
    h=grid['height_m'][ix,iy];iz=np.clip(((h[:,:,None]-z)/(h[:,:,None]/K)).astype(int),0,K-1)
    folder=OUT/'geometry/vdb';folder.mkdir(exist_ok=True)
    for i,q in enumerate(states):
        v=raw.copy();v[cent[0]:cent[-1]+1,cent[0]:cent[-1]+1,:]*=q['scatter_ratio'][ix[:,:,None],iy[:,:,None],iz]
        write_volume(folder/f'physics_{i:03d}.vdb',v,[a[0],a[0],z[0]],float(pitch))
    for f,idx in frames:
        path=folder/f'core_{f:04d}.vdb';origin=folder/f'physics_{int(np.floor(idx+.5)):03d}.vdb'
        if path.exists():path.unlink()
        try:os.link(origin,path)
        except OSError:shutil.copyfile(origin,path)
    v=next(o.data for o in bpy.context.scene.objects if o.type=='VOLUME')
    v.filepath=str(folder/'core_0001.vdb');v.is_sequence=True;v.frame_start=1;v.frame_duration=len(frames);v.sequence_mode='CLIP'
