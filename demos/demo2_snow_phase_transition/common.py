from pathlib import Path
import json
import numpy as np

SRC = Path(__file__).resolve().parent
OUT = SRC / "run"
CFG = json.loads((SRC / "config.json").read_text())
N, K, DX = CFG["cells_xy"], CFG["cells_depth"], CFG["pitch_m"]
AX = (np.arange(N) + 0.5 - N / 2) * DX
def save_json(path, obj):
    (OUT / path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
def interp_grid(a, x, y, axis):
    u,v = [np.clip((t-axis[0])/(axis[1]-axis[0]),0,len(axis)-1.000001) for t in (x,y)]
    i,j=u.astype(int),v.astype(int)
    f,g=u-i,v-j
    return (1-f)*((1-g)*a[i,j]+g*a[i,j+1])+f*((1-g)*a[i+1,j]+g*a[i+1,j+1])
def terrain(data, x, y):
    return interp_grid(data["height"],x,y,data["axis"])
def flight():
    return (2*CFG["freefall_height_m"]/9.81)**0.5
def film_time(frame, end):
    # Physical seconds at the requested 30 Hz presentation sample.
    s=(frame-1)/CFG["fps"]
    if s<3: return 0.
    if s<6: return (s-3)*0.090/3
    if s<9: return 0.090+(s-6)*(9.-0.090)/3
    if s<14: return 9.*(end/9.)**((s-9)/5)
    return end

