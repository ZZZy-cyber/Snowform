"""Give every snow grain its own material cell, from the moulded block through breakup."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree
from scipy.spatial.transform import Rotation


def power_cells(points, radius, edge):
    # A radical plane on the line between two grains is equidistant in power distance.
    # All optical pore space in the mould is partitioned between the physical grain IDs.
    tree=cKDTree(points)
    upper=np.array([edge/2,edge/2,edge])
    lower=np.array([-edge/2,-edge/2,0.])
    eye=np.eye(3)
    vertices=[];faces=[];owner=[];cell_volume=[];start=0
    for i,center in enumerate(points):
        reach,idx=tree.query(center,k=33);idx=idx[1:]
        while True:
            delta=points[idx]-center
            lengths=np.linalg.norm(delta,axis=1)
            cutoff=(lengths**2+radius[i]**2-radius[idx]**2)/(2*lengths)
            planes=np.vstack([np.c_[eye,center-upper],np.c_[-eye,lower-center],
                              np.c_[delta/lengths[:,None],-cutoff]])
            cell=HalfspaceIntersection(planes,np.zeros(3)).intersections
            # A distant large grain might also clip the first estimate; include every
            # possible cutter using this upper bound on the cell's circumradius.
            far=np.linalg.norm(cell,axis=1).max()
            limit=far+np.sqrt(far*far+radius.max()**2-radius[i]**2)
            if reach[-1]>=limit:break
            idx=np.array(tree.query_ball_point(center,limit+1e-12))
            idx=idx[idx!=i];reach=[np.inf]
        hull=ConvexHull(cell);tri=hull.simplices.copy()
        norm=np.cross(cell[tri[:,1]]-cell[tri[:,0]],cell[tri[:,2]]-cell[tri[:,0]])
        flip=(norm*hull.equations[:,:3]).sum(1)<0
        tri[flip]=tri[flip][:,[0,2,1]]
        faces.append(tri+start);start+=len(cell);vertices.append(cell+center)
        owner.extend([i]*len(cell));cell_volume.append(hull.volume)
    np.testing.assert_allclose(sum(cell_volume),edge**3,rtol=1e-7)
    return np.vstack(vertices),np.vstack(faces).astype('i'),np.array(owner,'i'),np.asarray(cell_volume)


def make_cells(file,folder):
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(file) as f:
        x=f['xyz'].astype(float);m=f['mass_kg'];r=f['diameter_m']/2
        degree=f['degree'];time=f['time_s'];w=f['angular_velocity'].astype(float)
        hit=json.loads(str(f['stats']))['first_floor_touch_s']
        edge=json.loads(str(f['config']))['experiment']['edge_m']
    first=int(np.searchsorted(time,hit))
    x0=x[first];N=len(m)
    verts,tri,owner,vol=power_cells(x0,r,edge)
    # Shared junctions move with their adjacent grains while the original network is intact.
    _,shared=np.unique(np.rint(verts/1e-11).astype('int64'),axis=0,return_inverse=True)
    counts=np.bincount(shared);starts=np.r_[0,np.flatnonzero(np.diff(owner))+1]
    mid=np.array([0,0,edge/2]);rounding=.000085
    core=np.clip(verts-mid,-edge/2+rounding,edge/2-rounding)
    corner=verts-mid-core
    smooth=mid+core+corner*np.minimum(1,rounding/np.maximum(np.linalg.norm(corner,axis=1),1e-15))[:,None]
    relative=smooth-x0[owner]
    # The small recess exposes individual surface boundaries at macro magnification.
    # The centre, mass and collision radius in the DEM file remain the physical values.
    relative*=.9985
    # Radial mapping to a faceted equivalent ice fragment, preserving the topology and IDs.
    rng=np.random.default_rng(7312);rotation=Rotation.random(N,random_state=rng)
    axes=rng.uniform([.84,.66,.55],[1.,.90,.82],(N,3))
    direction=relative/np.maximum(np.linalg.norm(relative,axis=1)[:,None],1e-15)
    local=np.einsum('nij,nj->ni',rotation.as_matrix()[owner].transpose(0,2,1),direction)
    az=np.arange(6)*np.pi/3
    sides=np.max((local[:,0,None]*np.cos(az)+local[:,1,None]*np.sin(az))/axes[owner,0,None],axis=1)
    caps=(abs(local[:,2])+.18*abs(local[:,1]))/axes[owner,2]
    gauge=np.maximum.reduce([sides,caps,np.ones(len(owner))*.92])
    crystal=local*r[owner,None]/gauge[:,None]
    crystal[:,1]*=axes[owner,1]
    optical_radius=np.maximum.reduceat(np.linalg.norm(relative,axis=1),starts)
    fraction=np.ones(N)
    lift=np.maximum(x[:,0,2]-x0[0,2],0.);lift[first:]=0.
    np.savez(folder/'mesh.npz',faces=tri,owner=owner,mass_kg=m,cell_volume_m3=vol,
             first=first,lift=lift,time_s=time,diameter_m=2*r)
    for i in range(first,len(time)):
        disp=x[i]-x0
        junction=np.stack([np.bincount(shared,weights=disp[owner,k])/counts for k in range(3)],axis=1)
        local_deform=junction[shared]-disp[owner]
        strain=np.maximum.reduceat(np.linalg.norm(local_deform,axis=1),starts)/optical_radius
        if i>first:
            dt=time[i]-time[i-1]
            target=np.sqrt(degree[i]/np.maximum(degree[first],1))
            fraction=target+(fraction-target)*np.exp(-dt/.00045)
            rotation=Rotation.from_rotvec(.5*dt*(w[i]+w[i-1]))*rotation
        keep=(fraction*np.exp(-(strain/.60)**2))[owner,None]
        angular=np.einsum('nij,nj->ni',rotation.as_matrix()[owner],crystal)
        offsets=keep*(relative+local_deform)+(1-keep)*angular
        # Seat a faceted footprint on the same plate as its effective collision core.
        # Away from the plate the display geometry stays centred on its physical grain.
        zmin=np.minimum.reduceat(offsets[:,2],starts)
        clearance=x[i,:,2]-r
        near=np.clip(1-clearance/(.6*r),0,1)
        offsets[:,2]+=(1-keep[:,0])*(( -r-zmin)*near)[owner]
        pos=(x[i,owner]+offsets).astype('f')
        pos[:,2]=np.maximum(0.,pos[:,2])
        np.save(folder/f'{i:04d}.npy',pos)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('cache',type=Path);ap.add_argument('folder',type=Path)
    args=ap.parse_args();make_cells(args.cache,args.folder)
