"""Independent, geometry-native cross-gap test on all wet lips including film-only regions."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from support import S3,D4,read,atomic_json

def native_surface(path):
    with np.load(path) as x:
        v,f,src=x['vertices_m'],x['triangles'],x['source_node']
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    graph=sparse.coo_matrix((np.ones(2*len(f),bool),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),shape=(len(v),len(v)))
    _,comp=connected_components(graph,directed=False)
    tags=comp[f[:,0]]
    vol=np.bincount(tags,np.einsum('ij,ij->i',v[f[:,0]]-v.mean(axis=0),cross)/6)
    ok=tags==np.argmax(vol);f=f[ok];cross=cross[ok]
    z=cross[:,2]
    wall=np.abs(z)<=1e-10*np.linalg.norm(cross,axis=1)
    up=np.unique(f[(z>0)&~wall]);dn=np.unique(f[(z<0)&~wall])
    seam=np.union1d(np.intersect1d(up,dn),np.unique(f[wall]))
    # Repeated material indices are genuine multiple native contact samples; keep
    # each actual external rim vertex, excluding sealed cavity surfaces by connectivity.
    main=np.unique(f)
    return v[seam],src[seam],cKDTree(v[main,:2])

def test_rim(pts,indices,solid,h,side,adaptive=False):
    dep=h[indices]
    wet=np.flatnonzero(dep>1e-6)
    if not len(wet):return None
    tree=cKDTree(pts[:,:2]);radius=max(90e-6,2*dep.max())
    hits=tree.query_ball_point(pts[wet,:2],np.maximum(90e-6,2*dep[wet]) if adaptive else radius)
    a=np.repeat(wet,[len(i) for i in hits]);b=np.concatenate(hits)
    pairs=np.sort(np.column_stack((a,b)),axis=1)
    pairs=np.unique(pairs,axis=0)
    a,b=pairs.T
    gap=np.linalg.norm(pts[b]-pts[a],axis=1)
    # 2-pitch openings and free midpoint against actual native xy samples. Rejection
    # allows a claimed positive only when the interior is clearly outside the ice shell.
    ok=(gap>16e-6)&(np.linalg.norm(pts[b,:2]-pts[a,:2],axis=1)>16e-6)
    a,b,gap=a[ok],b[ok],gap[ok]
    if not len(a):return None
    ok=solid.query((pts[a,:2]+pts[b,:2])/2)[0]>7.e-6
    for x in [.32,.68]:ok&=solid.query((1-x)*pts[a,:2]+x*pts[b,:2])[0]>4.8e-6
    a,b,gap=a[ok],b[ok],gap[ok]
    if not len(a):return None
    ratio=(dep[a]+dep[b])/gap
    k=np.argmax(ratio)
    return dict(side=side,screened=len(gap),possible=int((ratio>=1).sum()),max_ratio=float(ratio[k]),
                gap_um=float(gap[k]*1e6),depth_a_um=float(dep[a[k]]*1e6),depth_b_um=float(dep[b[k]]*1e6),
                a_xyz_m=pts[a[k]].tolist(),b_xyz_m=pts[b[k]].tolist(),
                source_node_a=int(indices[a[k]]),source_node_b=int(indices[b[k]]),
                gap_um_q10_q50_q90=(np.quantile(gap,[.1,.5,.9])*1e6).tolist())

def main():
    p=argparse.ArgumentParser();p.add_argument('--transport',type=Path,default=S3/'run/transport')
    p.add_argument('--timeline',type=Path,default=S3/'run/sunrise/timeline.json');p.add_argument('--indices',type=int,nargs='+')
    p.add_argument('--adaptive',action='store_true');args=p.parse_args()
    root=args.transport;(root/'benchmarks').mkdir(exist_ok=True);t=read(args.timeline)['states']
    rows=[];last_path=None
    for r in t:
        if r['melt_fraction']==0 or (args.indices and r['index'] not in args.indices):continue
        x=np.load(root/'states'/f"state_{r['index']:04d}.npz")
        geo=D4/r['geometry_file']
        if geo!=last_path:pts,src,solid=native_surface(geo);last_path=geo
        N=158614
        for side in [1,-1]:
            area=np.zeros(N);volume=np.zeros(N)
            mask=x['film_side']==side
            idx=x['film_node'][mask];area[idx]=x['film_area_m2'][mask];volume[idx]=x['film_volume_m3'][mask]
            off=x['pool_source_offsets']
            for j in np.flatnonzero(x['pool_side']==side):
                sl=slice(off[j],off[j+1]);np.add.at(volume,x['pool_source_node'][sl],x['pool_source_volume_m3'][sl])
            h=np.divide(volume,area,out=np.zeros(N),where=area>0)
            result=test_rim(pts,src,solid,h,side,args.adaptive)
            if result:rows.append(dict(index=r['index'],t_phys_s=r['t_phys_s'],**result))
    if rows:
        best=max(rows,key=lambda x:x['max_ratio'])
    else:best=None
    atomic_json(root/'benchmarks/open_gap_rims.json',dict(lips='all native external top/bottom seams and vertical wall vertices',
             lower_resolved_opening_m=16e-6,one_side_depth_floor_m=1e-6,observations=rows,best=best,
             potential_contacts=sum(x['possible'] for x in rows)))
    print(best,flush=True)
if __name__=='__main__':main()
