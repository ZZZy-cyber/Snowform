"""Voxelise the union of closed boot/binding mesh pieces, on the actual ski coordinates."""
from pathlib import Path
import numpy as np
import build_ski

PITCH=.0025
ORIGIN=np.array([-.268129,-.091317,-.010891],float)
DIMS=(211,74,123)

def geometry():
    parts=[]
    def capture(material, points, polys):
        edges={}
        for poly in polys:
            for ia,ib in zip(poly,poly[1:]+poly[:1]):
                e=tuple(sorted((ia,ib)));edges[e]=edges.get(e,0)+1
        if any(count!=2 for count in edges.values()):
            return  # the decorational open ring shares its boundary with closed liner
        faces=[(poly[0],poly[i],poly[i+1]) for poly in polys for i in range(1,len(poly)-1)]
        parts.append((np.asarray(points),faces))
    previous=build_ski.patch
    try:
        build_ski.patch=capture
        build_ski.binding()
        build_ski.boot()
    finally:
        build_ski.patch=previous
    return parts

def occupancy():
    xyz=[ORIGIN[k]+np.arange(DIMS[k])*PITCH for k in range(3)]
    solid=np.zeros(DIMS,bool)
    for vertices,faces in geometry():
        toggles=np.zeros(DIMS,np.uint8)
        for face in faces:
            a,b,c=vertices[list(face)]
            e,f=b-a,c-a
            det=e[0]*f[1]-e[1]*f[0]
            if abs(det)<1.e-13:continue
            lo=np.maximum(np.floor((np.min([a,b,c],axis=0)-ORIGIN)/PITCH).astype(int),0)
            hi=np.minimum(np.ceil((np.max([a,b,c],axis=0)-ORIGIN)/PITCH).astype(int)+1,DIMS)
            i,j=np.mgrid[lo[0]:hi[0],lo[1]:hi[1]]
            x,y=xyz[0][i]-a[0],xyz[1][j]-a[1]
            u,v=(x*f[1]-y*f[0])/det,(y*e[0]-x*e[1])/det
            crosses=(u>=0)&(v>=0)&(u+v<=1)
            z=a[2]+u[crosses]*e[2]+v[crosses]*f[2]
            k=np.ceil((z-ORIGIN[2])/PITCH).astype(int)
            np.bitwise_xor.at(toggles,(i[crosses],j[crosses],k),1)
        interior=(np.cumsum(toggles,axis=2)&1).astype(bool)
        if interior[:,:,-1].any():raise RuntimeError('Open ray in accessory mesh')
        solid|=interior
    return np.ascontiguousarray(solid,dtype='u1')

if __name__=='__main__':
    solid=occupancy()
    dst=Path(__file__).resolve().parents[1]/'assets'/'accessory_solid.npz'
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst,solid=solid,pitch=PITCH,origin=ORIGIN)
    print(f'{solid.sum()} occupied voxels in {dst}')
