"""Explicit physical and presentation clock mapping; held and moving-camera shots are identified."""
import csv,sys,numpy as np
from pathlib import Path
from spectral_caustics import OUT
def write(run,heat,dest=None,geometry='geometry'):
    ledger=np.genfromtxt(heat/'ledger.csv',delimiter=',',names=True);end=ledger['t_s'][-1]
    rows=[]
    for frame in range(1,451):
        if frame<=60: shot,sec,folder,idx,action=1,0.,run,0,'release hold'
        elif frame<=150:
            idx=frame-60;shot,sec,folder,action=2,idx*.8/90,run,'impact'
        elif frame<=240:
            idx=frame-60;shot,sec,folder,action=3,.8+(idx-90)*4.2/90,run,'settling'
        elif frame<=390:
            idx=frame-241;shot,sec,folder,action=4,5+idx*end/149,heat,'melt time lapse'
        else:shot,sec,folder,idx,action=5,5+end,heat,149,'final state camera orbit'
        subfolder='edge_geometry' if geometry=='render_geometry' and folder==heat else geometry
        rows.append([frame,(frame-1)/30,shot,sec,action,str((folder/subfolder/f'{idx:03d}.npz').relative_to(OUT))])
    with (dest or OUT/'timeline.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['frame','screen_s','shot','physical_s','action','geometry']);w.writerows(rows)
if __name__=='__main__':write(OUT/sys.argv[1],OUT/sys.argv[2],OUT/sys.argv[3] if len(sys.argv)>3 else None,sys.argv[4] if len(sys.argv)>4 else 'geometry')
