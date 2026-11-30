"""Bulk-snow volume-fraction interface shared by material shedding and the rendered surface."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from deform_surface import splat

PITCH=.008
WIDTH=1.48
LEVEL=.36

def smooth_grounded(field,origin_z):
    # Reflect the smoothed occupancy at the horizontal support. A zero-padded
    # floor otherwise rounds away the footprint even where snow rests on it.
    field=gaussian_filter(field,WIDTH)
    floor=int(round(-origin_z/PITCH))
    if 0<=floor<field.shape[2]:
        count=min(floor+1,field.shape[2]-floor)
        field[:,:,floor:floor+count]+=field[:,:,floor-np.arange(count)]
        field[:,:,:floor]=0.
    return field


class SnowInterface:
    def __init__(self, x, vol):
        self.origin=np.floor(x.min(axis=0)/PITCH)*PITCH-6*PITCH
        shape=np.ceil((x.max(axis=0)-self.origin)/PITCH).astype(int)+7
        self.f=smooth_grounded(splat((x-self.origin)/PITCH,vol/PITCH**3,tuple(shape)),self.origin[2])
        self.grad=np.gradient(self.f,PITCH)

    def sample(self, x, field=None):
        return map_coordinates(self.f if field is None else field,((x-self.origin)/PITCH).T,
                               order=1,mode='constant',cval=0.,prefilter=False)

    def patches(self, markers, support):
        # Intersect a donor-sized line with the visible solid fraction isosurface.
        # A donor that cannot reach an exposed face never supplies a packet.
        normal=-np.stack([self.sample(markers,g) for g in self.grad],axis=1)
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-12)
        lo=markers-support[:,None]*normal;hi=markers+support[:,None]*normal
        exposed=(self.sample(lo)>=LEVEL)&(self.sample(hi)<LEVEL)&(normal[:,2]>-.10)
        for _ in range(10):
            mid=(lo+hi)*.5
            inside=self.sample(mid)>=LEVEL
            lo=np.where(inside[:,None],mid,lo)
            hi=np.where(inside[:,None],hi,mid)
        return (lo+hi)*.5,normal,exposed

    def top(self, positions):
        surface=self.f>=LEVEL
        k=surface.shape[2]-1-np.argmax(surface[:,:,::-1],axis=2)
        a,b=np.indices(k.shape)
        above=np.minimum(k+1,surface.shape[2]-1)
        frac=(self.f[a,b,k]-LEVEL)/np.maximum(self.f[a,b,k]-self.f[a,b,above],1e-9)
        z=np.where(surface.any(axis=2),self.origin[2]+PITCH*(k+np.clip(frac,0,1)),0)
        return map_coordinates(z,((positions[:,:2]-self.origin[:2])/PITCH).T,order=1,mode='constant')
