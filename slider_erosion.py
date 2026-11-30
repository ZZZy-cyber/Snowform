"""Release a bounded fine fraction from moving, shearing patches of the bulk-snow interface."""
import numpy as np
from scipy.spatial import cKDTree
from snow_interface import LEVEL, PITCH, SnowInterface


class SurfaceErosion:
    def __init__(self,parent,threshold,spacing,rng,side_shedding=False):
        self.parent=parent; self.threshold=threshold;self.spacing=spacing
        raw=rng.uniform(-.5,.5,(len(parent),3))
        self.marker=raw*spacing
        self.distance=np.zeros(parent[-1]+1)
        self.birth_time=np.full(len(parent),-1.)
        self.birth_position=np.zeros_like(raw);self.birth_velocity=np.zeros_like(raw)
        self.birth_residual=np.zeros(len(parent));self.birth_donor_distance=np.zeros(len(parent))
        self.birth_face_distance=np.zeros(len(parent))
        self.first_touch_time=None
        self.side_shedding=side_shedding
        self.front_loaded=np.zeros(len(self.distance),bool)
        self.birth_side=np.zeros(len(parent),bool)

    def release(self,x,v,volume,body,half,load,dt,t,speed_limit,state,pos,vel,interface):
        # The front edge and the two side lips can shear material. The finite
        # distance is one interpolation support around the physical face.
        s=self.spacing; local=x-body[:3]
        face=np.maximum(abs(local[:,0]-half),np.maximum(abs(local[:,1])-half,abs(local[:,2])-half))
        if self.side_shedding:
            side_gap=np.maximum(abs(abs(local[:,1])-half),
                                np.maximum(abs(local[:,0])-half,abs(local[:,2])-half))
            side_near=(side_gap<2*s)&(abs(local[:,0])<=half+s)
            near=(face<2*s)|(side_near&self.front_loaded)
        else:
            near=face<2*s
        candidates=np.flatnonzero(near&(np.linalg.norm(v,axis=1)>speed_limit))
        if load<=0 or len(candidates)==0:return
        axis=np.linspace(-half,half,int(np.ceil(4*half/PITCH))+1)
        y,z=np.meshgrid(axis,axis)
        front=body[:3]+np.stack([np.full_like(y,half),y,z],axis=-1).reshape(-1,3)
        if interface.sample(front).max()<LEVEL:return
        if self.first_touch_time is None:self.first_touch_time=t
        if self.side_shedding:
            self.front_loaded[candidates[face[candidates]<1.5*s]]=True
        ids=cKDTree(x).query(x[candidates],k=18)[1]
        dr=x[ids]-x[candidates,None];dv=v[ids]-v[candidates,None]
        weights=np.exp(-np.sum(dr*dr,axis=2)/(2*s*s))
        transpose=(dr*weights[:,:,None]).transpose(0,2,1)
        grad=np.linalg.solve(transpose@dr+1e-8*np.eye(3),transpose@dv)
        rate=.5*(grad+grad.transpose(0,2,1))
        rate-=np.trace(rate,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
        shear=s*np.sqrt(2*np.sum(rate**2,axis=(1,2)))
        self.distance[candidates]+=dt*np.maximum(0.,shear-.1*speed_limit)
        eligible=np.zeros(len(x),bool);eligible[candidates]=shear>.1*speed_limit
        packets=np.flatnonzero((state==0)&eligible[self.parent]&(self.distance[self.parent]>=self.threshold))
        if not len(packets):return
        donors=self.parent[packets]
        diam=np.cbrt(volume[donors]); marker=x[donors]+self.marker[packets]*(diam/s)[:,None]
        points,normals,valid=interface.patches(marker,.56*diam)
        dist=np.linalg.norm(points-x[donors],axis=1)
        gap=np.max(abs(points-body[:3]),axis=1)-half
        edge=np.maximum(abs(points[:,1:]-body[1:3])-half,0.)
        face_distance=np.sqrt((points[:,0]-body[0]-half)**2+np.sum(edge*edge,axis=1))
        on_side=np.zeros(len(packets),bool)
        if self.side_shedding:
            local_patch=points-body[:3]
            excess=np.maximum(abs(local_patch[:,[0,2]])-half,0.)
            side_distance=np.sqrt((abs(local_patch[:,1])-half)**2+np.sum(excess**2,axis=1))
            on_side=self.front_loaded[donors]&(side_distance<face_distance)
            face_distance=np.where(on_side,side_distance,face_distance)
        # A new source must lie on an exposed patch contiguous with the contact edge.
        valid&=(dist<=.90*diam)&(gap>0)&(points[:,2]>.002)&(face_distance<=s)
        # A buried slider face has no path to the surrounding air, even when
        # an interpolated isocontour crosses a thin gap against the block.
        for reach in (.5*PITCH,PITCH,2*PITCH):
            outside=points+normals*reach
            valid&=(np.max(abs(outside-body[:3]),axis=1)>half)&(interface.sample(outside)<LEVEL)
        ids=packets[valid];src=donors[valid];surface=points[valid]
        if not len(ids):return
        G=grad[np.searchsorted(candidates,src)]
        u=v[src]+np.einsum('ni,nij->nj',surface-x[src],G)
        # Start exactly at the moving material patch with its interpolated velocity.
        # The air solver and drag determine which parcels actually rise.
        pos[ids]=surface;vel[ids]=u;state[ids]=1
        self.birth_time[ids]=t; self.birth_position[ids]=surface;self.birth_velocity[ids]=u
        self.birth_residual[ids]=abs(interface.sample(surface)-LEVEL)
        self.birth_donor_distance[ids]=dist[valid]
        self.birth_face_distance[ids]=face_distance[valid]
        self.birth_side[ids]=on_side[valid]

    def records(self,used):
        return dict(first_touch_time=np.nan if self.first_touch_time is None else self.first_touch_time,
                    **{key:getattr(self,key)[used] for key in ('birth_time','birth_position','birth_velocity',
                'birth_residual','birth_donor_distance','birth_face_distance','birth_side')})
