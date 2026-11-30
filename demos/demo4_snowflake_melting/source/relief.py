"""Reconstruct both basal surfaces over an editable, normalized outline. Internal unit: mm."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import thin

ROOT=Path(__file__).resolve().parents[1]


def trim_short_tips(bones,limit):
    """Remove tiny terminal spurs caused by optical outline sampling; retain real junctions."""
    bones=bones.copy()
    neighbors=np.ones((3,3),int)
    deg=ndi.convolve(bones.astype('i4'),neighbors)-bones
    for start in np.argwhere(bones&(deg==1)):
        path=[tuple(start)]
        previous=None
        while len(path)<=limit:
            y,x=path[-1]
            options=[(y+j,x+i) for j in (-1,0,1) for i in (-1,0,1)
                     if (j or i) and bones[y+j,x+i] and (y+j,x+i)!=previous]
            if len(options)!=1:
                break
            previous=path[-1]
            path.append(options[0])
        if len(path)<=limit and deg[path[-1]]>=3:
            yy,xx=np.array(path[:-1]).T
            bones[yy,xx]=False
    return bones


class CrystalField:
    def __init__(self,cfg):
        ref=json.loads((ROOT/'config/left_crystal_outline.json').read_text())
        self.radius=cfg['mean_radius_mm']
        self.shoulder_growth=cfg.get('shoulder_growth_mm',0.)
        self.crown_limit=cfg.get('crown_limit_mm',.1165)
        self.spacing=self.radius/515.
        self.n=1171
        self.mid=self.n//2
        self.axes=np.deg2rad(ref['primary_axes_deg'])
        self.contours=[np.array(c)*self.radius for c in ref['contours']]
        shape=Image.new('1',(self.n,self.n))
        draw=ImageDraw.Draw(shape)
        for k,c in enumerate(self.contours):
            points=[tuple(p) for p in (c/self.spacing+self.mid).round().astype(int)]
            draw.polygon(points,fill=k==0)
        mask=np.asarray(shape).astype(bool)
        self.distance=ndi.gaussian_filter((ndi.distance_transform_edt(mask)
                                    -ndi.distance_transform_edt(~mask))*self.spacing,1.15)
        bone=trim_short_tips(thin(mask),12)
        self.skeleton=bone
        dist_skel,near=ndi.distance_transform_edt(~bone,return_indices=True)
        self.axis_dist=ndi.gaussian_filter(dist_skel*self.spacing,1.2)
        self.local_radius=ndi.gaussian_filter(self.distance[tuple(near)],2.5)
        # Bounded geometric relief, repeated from a seeded band-limited field.
        rng=np.random.default_rng(cfg['seed'])
        self.waves=[(rng.uniform(0,2*np.pi),rng.uniform(.033,.069),rng.uniform(0,2*np.pi))
                    for _ in range(8)]

    def interp(self,arr,uv):
        return ndi.map_coordinates(arr,uv,order=1,mode='nearest')

    def sample(self,xy,outline_only=False):
        uv=(xy[:,::-1]/self.spacing+self.mid).T
        edge=self.interp(self.distance,uv)
        if outline_only:
            return edge
        x,y=xy.T
        radius=np.hypot(x,y)
        angle=np.arctan2(y,x)
        turns=angle[:,None]-self.axes
        sector=np.argmax(np.cos(turns),axis=1)
        ax=self.axes[sector]
        along=x*np.cos(ax)+y*np.sin(ax)
        lateral=-x*np.sin(ax)+y*np.cos(ax)
        across=abs(lateral)
        dist=self.interp(self.axis_dist,uv)
        width=np.clip(self.interp(self.local_radius,uv),.016,.26)
        # The wide main veins fan out before forking; smaller forks follow their own medial axes.
        primary_w=.027+.12*radius/self.radius
        main=np.exp(-(across/(primary_w+.001))**2)
        fork=np.clip(1-dist/(.80*width+.005),0,1)
        side=np.clip(edge/.027,0,1)
        bevel=np.clip(edge/(.025+.17*width),0,1)
        # Choose the nearest of the six crystallographic axes for the finer ribs.
        # Long grooves diverge slightly across each sector and disappear near the rim.
        fan=across/(1+.64*np.maximum(along,0))
        veins=(.5+.5*np.cos(2*np.pi*fan/.033))**2
        ribs=(.5+.5*np.cos(2*np.pi*(dist+.11*edge)/.038))**2
        # Low, interrupted growth terraces parallel to oblique prism facets.
        growth=(along-.58*across)/(.105+.012*np.cos(3*ax))
        shelves=np.maximum(0,1-abs(growth-np.rint(growth))/.22)
        noise=sum(np.sin(2*np.pi*(x*np.cos(a)+y*np.sin(a))/w+p)
                  for a,w,p in self.waves)/4.
        terminal=np.clip((radius/self.radius-.53)/.47,0,1)
        frost=(.0007+.0021*terminal)*(1.-.52*main)*noise
        core=.020*np.exp(-radius/.23)
        crown=.013*fork + .020*main*(1-.70*terminal)
        upper=.0026+.0044*side + bevel*(.006+core+crown+.0075*main*veins+
                                         .004*(1-main)*ribs+.0032*shelves+frost)
        underside=.0026+.0030*side+bevel*(.005+core*.65+.008*fork+.008*main+
                                          .002*main*veins-.32*frost)
        # Broader prism walls and raised shoulders, with a separate finite crown and thin tips.
        broad=.24+.76*np.clip(width/.125,0,1)
        shoulder=broad*(.30+.70*np.clip(edge/.035,0,1))*(1-.58*terminal)
        room=np.maximum(self.crown_limit-upper-underside,0.)
        extra=room*(-np.expm1(-self.shoulder_growth*shoulder/np.maximum(room,1e-10)))
        upper+=.68*extra
        underside+=.32*extra
        plane=.0044*np.sin(1.6*x+.5)*np.sin(2.1*y-.3)+.0012*x*y
        return plane+upper,plane-underside

    def primary_lengths(self):
        c=self.contours[0]
        a=np.arctan2(c[:,1],c[:,0])
        return [float(np.linalg.norm(c[np.cos(a-ax)>.98],axis=1).max()) for ax in self.axes]
