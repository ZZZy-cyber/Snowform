"""Sample Snow 02's height field on material coordinates; no time-dependent noise."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

@lru_cache(maxsize=1)
def measured_height():
    path=Path(__file__).resolve().parent/'assets'/'snow_02'/'snow_02_disp_2k.jpg'
    with Image.open(path) as image:height=np.asarray(image.convert('L'),dtype='f')/255.
    return height-height.mean()

def relief(uv,amplitude=.035):
    height=measured_height()
    coords=np.stack([(-uv[:,1]%1)*height.shape[0]-.5,(uv[:,0]%1)*height.shape[1]-.5])
    return amplitude*map_coordinates(height,coords,order=1,mode='grid-wrap',prefilter=False)
