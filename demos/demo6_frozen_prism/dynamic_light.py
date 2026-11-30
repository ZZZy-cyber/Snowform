"""Trace the actual split interfaces, explicit transformed pockets, and stone receiver."""
import argparse,json
import numpy as np
from photons import trace
from spectral_caustics import OUT,BUBBLE,STONE
from geometry import join,rigid
from pathlib import Path
class Lighting:
    def __init__(self):
        init=np.load(OUT/'interfaces.npz')
        self.pores=self.extract(init,BUBBLE)
        self.receiver=self.extract(init,STONE)
        center,R=rigid(OUT,0)
        self.local=(self.pores[0]-center)@R
        self.count=np.load(OUT/'specimen.npz')['radii'].shape[0]
    @staticmethod
    def extract(data,kind):
        mask=data['inside']==kind
        idx,tri=np.unique(data['f'][mask],return_inverse=True)
        return data['v'][idx],tri.reshape(-1,3),data['inside'][mask],data['outside'][mask]
    def solve(self,state,packets,step,side):
        from scratches import optical_surface
        state=optical_surface(state)
        v,f,mi,mo=self.pores
        mask=np.repeat(state['bubble_active'],len(f)//self.count) if 'bubble_active' in state else np.ones(len(f),bool)
        geom=join([(state['v'],state['f'],state['inside'],state['outside']),
                   (self.local@state['rotation'].T+state['center'],f[mask],mi[mask],mo[mask]),self.receiver])
        return trace(geom,packets,step,side,611)
def batch(files,packets,step,side):
    lamp=Lighting()
    for path in files:
        folder=path.parent.parent/'light';folder.mkdir(exist_ok=True)
        field,rgb,wl,stats=lamp.solve(np.load(path),packets,step,side)
        np.savez_compressed(folder/path.name,E_band_W_m2=field.astype('f4'),linear_rgb=rgb.astype('f4'),wavelength_nm=wl,extent_xy_m=[-.30,.30,-.25,.25])
        (folder/path.with_suffix('.json').name).write_text(json.dumps(stats,indent=2))
        print(path.stem,stats['interface_error']/stats['incident_W'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',type=Path,nargs='+');p.add_argument('--packets',type=int,default=1048576)
    p.add_argument('--step',type=int,default=10);p.add_argument('--side',type=int,default=128)
    a=p.parse_args();batch(a.files,a.packets,a.step,a.side)
