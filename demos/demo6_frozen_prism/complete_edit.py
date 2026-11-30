"""Physical shutter times for the approved Rect28 1156-frame camera edit."""
import csv
import hashlib
import math
from pathlib import Path

from entry_ramp import clock

CAMERA_SHA256 = '1ad347600ef7fe1b33d509ea903a8004981454bc5a537357157ef84f050eb02a'
FRAMES = 1156
HANDOFF = 402 / 30
LATE = 1007

def physical(frame):
    if not 1 <= frame <= FRAMES:
        raise ValueError(frame)
    if frame < LATE:
        return clock((frame-1)/30)
    return HANDOFF + (58.3-5) + (frame-LATE)/30

def thermal_time(t):
    return 5 + max(0., t-HANDOFF)

def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CAMERA_SHA256:
        raise ValueError('Camera file differs from the archived Rect28 movie')
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    assert {int(r['frame']) for r in rows} == set(range(1, FRAMES+1))
    for k in range(451,FRAMES+1):
        if k != LATE:
            assert math.isclose(physical(k)-physical(k-1),1/30,abs_tol=1e-12)
    assert math.isclose(thermal_time(physical(FRAMES)),float(rows[-1]['physical_s']))
    return rows

if __name__=='__main__':
    import sys
    rows=audit(Path(sys.argv[1]))
    print(f'{len(rows)} camera rows, {FRAMES} frames, last native step {math.ceil(physical(FRAMES)*30-1e-8)}')
