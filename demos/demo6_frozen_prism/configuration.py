"""Keep the original exposure controls and revised specimen in distinct cache trees."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent / 'run'
VARIANT=os.environ.get('FROZEN_PRISM_VARIANT','')
CHISELED=VARIANT=='chiseled'
CHIPPED=VARIANT in ('chipped','chiseled')
OUT=BASE/VARIANT if CHIPPED else BASE
# A neutral window shade just upstream of the dry wall admits direct daylight through a slit.
SOLAR_DEG=(57.,0.) if CHIPPED else (40.,30.)
WINDOW_X=.135
WINDOW_CENTER_Y=-.024
WINDOW_CENTER_Z=.172
WINDOW_WIDTH_Y=.105
WINDOW_HEIGHT=.0011
SHADE_TRANSMISSION=.12

# First 450 screen frames, with release at frame 19 and one state per 1/30 s.
GEOMETRY_PRESSURE = os.getenv('PRISM_GEOMETRY_PRESSURE') == '1'
COMPLETE_EDIT = os.getenv('PRISM_COMPLETE_EDIT') == '1'
RECT_DYNAMIC_FRAMES = 450-19 if GEOMETRY_PRESSURE else 150
if COMPLETE_EDIT:
    import math
    from complete_edit import FRAMES, physical
    RECT_DYNAMIC_FRAMES = math.ceil(physical(FRAMES)*30-1e-8)
