"""Exposure times and the metered water inventory, in physical seconds and kg."""
import numpy as np

def smooth(u):
    u=np.clip(u,0.,1.)
    return u*u*(3.-2.*u)
def mass(d,c):
    return np.pi/6*(d['diameter_mm']*.001)**3*c['water_density']
def inventory(t,d,c):
    hit=d['impact_s'];fall=(2*c['freefall_height_m']/9.81)**.5
    feed=smooth((t-hit+fall+c['feed_s'])/c['feed_s'])
    transfer=smooth((t-hit)/c['transfer_s'])
    dose=mass(d,c)
    return dose*(1-feed),dose*(feed-transfer),dose*transfer
def film_times(c,end):
    frames=[1,60];times=[0.,0.]
    fall=(2*c['freefall_height_m']/9.81)**.5
    for d in c['drops']:
        f=d['impact_frame'];h=d['impact_s']
        frames.extend([f-12,f-9,f,f+5,f+8])
        times.extend([h-fall-c['feed_s'],h-fall,h,h+c['transfer_s'],h+.12])
    frames.extend([271,361,481,600]);times.extend([c['drops'][-1]['impact_s']+1.,75.,end,end])
    ts=np.interp(np.arange(1,601),frames,times)
    start=ts[360]
    ts[360:481]=np.geomspace(start,end,121)
    return ts

