"""Signed tetrahedral moments and reduced aerodynamic properties of the native ice shell."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, distance

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE
OUT = STAGE / 'run' / 'motion'
RHO_ICE = 917.


def load_body():
    src = ROOT / 'geometry/crystal.npz'
    with np.load(ROOT / 'cache/state_0000.npz') as state:
        expected_mass = float(state['ice_mass_kg'].sum())
    with np.load(src) as data:
        points=data['vertices_m']
        faces=data['triangles']
        ids=data['air_pocket_id']
        ext=ids==0
        pores=len(np.unique(ids[~ext]))
    tri=points[faces]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    signed=np.einsum('ij,ij->i',tri[:,0],n)/6
    volume=signed.sum()
    abc=tri.sum(axis=1)
    center=(signed @ abc)/(4*volume)
    moment=abc.T @ (signed[:,None]*abc)
    for j in range(3):
        v=tri[:,j]
        moment+=v.T @ (signed[:,None]*v)
    central=RHO_ICE*(moment/20-volume*np.outer(center,center))
    inertia=np.eye(3)*np.trace(central)-central
    xy=points[:,:2]
    hull=ConvexHull(xy)
    d=distance.cdist(xy[hull.vertices],xy[hull.vertices]).max()
    projected=np.maximum(0,n[ext,2]).sum()/2
    bottom_ids=np.unique(faces[ext & (n[:,2]<0)])
    outer_points=points[np.unique(faces[ext])]
    return dict(source=str(src.relative_to(ROOT)),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        mass_kg=RHO_ICE*volume,volume_m3=volume,center_m=center,inertia_kg_m2=inertia,
        diameter_m=d,projected_area_m2=projected,area_ratio=projected/(np.pi*(d*.5)**2),
        projected_area_edge_m2=np.linalg.norm(n[ext,:2],axis=1).sum()/np.pi/2,
        source_vertices=len(points),source_triangles=len(faces),closed_air_pockets=pores,
        bottom=points[bottom_ids]-center,outer_points=outer_points-center,expected_mass=expected_mass)


if __name__=='__main__':
    body=load_body()
    print({k:v for k,v in body.items() if k not in ('bottom','outer_points')})
