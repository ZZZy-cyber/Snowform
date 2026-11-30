"""Verify two wet, outward-facing lips using exact projected crystal triangles.

Two coats overlapping in a vertical-height bound flag a hypothesis, not a liquid
neck. Restrict to boundaries on the outer projected loop, require a clear chord,
and credit only nearby, graph-connected wetted sources on each bank.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from support import S3,D4,Material,Support,read,atomic_json
from tracked_contacts import field
from local_support import component

def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def projected_main(path,sign):
    with np.load(path) as x:v,f,source=x['vertices_m'],x['triangles'],x['source_node']
    g=sparse.coo_matrix((np.ones(2*len(f),bool),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),shape=(len(v),len(v)))
    _,comp=connected_components(g,directed=False)
    n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    vol=np.bincount(comp[f[:,0]],np.einsum('ij,ij->i',v[f[:,0]]-v.mean(0),n)/6)
    select=(comp[f[:,0]]==np.argmax(vol))&(sign*n[:,2]>1.e-10*np.linalg.norm(n,axis=1))
    f=f[select] if sign==1 else f[select][:,::-1]
    assert np.all(cross(v[f[:,1],:2]-v[f[:,0],:2],v[f[:,2],:2]-v[f[:,0],:2])>0)
    edge=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    _,j,c=np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=edge[j[c==1]]
    ids,ij=np.unique(boundary,return_inverse=True);ij=ij.reshape(-1,2)
    i,j=ij.T;pts=v[ids];vec=pts[j,:2]-pts[i,:2];normal=np.zeros((len(ids),2))
    right=np.column_stack((vec[:,1],-vec[:,0]))
    np.add.at(normal,i,right);np.add.at(normal,j,right)
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1.e-30)
    g=sparse.coo_matrix((np.ones(len(ij),bool),(i,j)),shape=(len(ids),len(ids)))
    _,loop=connected_components(g,directed=False)
    areas=np.bincount(loop[i],.5*cross(pts[i,:2],pts[j,:2]))
    return pts,source[ids],normal,loop,areas,v[f,:2]

def segment_covered(tris,tree,rad,pa,pb):
    # Half-plane clipping; a projected ice triangle can block the chord only when
    # its three closed half spaces overlap for a non-negligible *interior* interval.
    d=pb-pa;ln=np.linalg.norm(d);ids=tree.query_ball_point(.5*(pa+pb),.5*ln+rad)
    t=tris[ids];edges=np.roll(t,-1,axis=1)-t
    p=cross(edges,pa[None,None,:]-t);a=cross(edges,d)
    lo=np.zeros(len(t));hi=np.ones(len(t));use=np.ones(len(t),bool)
    for j in range(3):
        pos=a[:,j]>1e-24;neg=a[:,j]<-1e-24
        lo[pos]=np.maximum(lo[pos],-p[pos,j]/a[pos,j])
        hi[neg]=np.minimum(hi[neg],-p[neg,j]/a[neg,j])
        use&=pos|neg|(p[:,j]>=-1e-23)
    return bool(np.any(use&((np.minimum(hi,1.-1.e-6)-np.maximum(lo,1.e-6))*ln>1e-9)))

def test(row,mat,config,transport):
    idx=row['index']
    with np.load(transport/'states'/f'state_{idx:04d}.npz') as f:x={k:f[k] for k in f}
    sup=Support(mat,row,config);q=sup.side_surfaces;V,P,bid,depth=field(x,q,mat.n)
    sides=[];results=[]
    for s in [0,1]:
        sign=1-2*s
        pts,src,norm,loop,areas,tris=projected_main(D4/row['geometry_file'],sign)
        center=tris.mean(axis=1);rad=np.linalg.norm(tris-center[:,None,:],axis=2).max();tree=cKDTree(center)
        tree_rim=cKDTree(pts[:,:2]);h=depth[s,src];wet=np.flatnonzero(h>=1e-6)
        hits=tree_rim.query_ball_point(pts[wet,:2],2*h[wet])
        ai=np.repeat(wet,[len(a) for a in hits]);bi=np.concatenate(hits) if len(hits) else np.empty(0,int)
        a,b=np.unique(np.sort(np.stack((ai,bi),axis=1),axis=1),axis=0).T
        ray=pts[b,:2]-pts[a,:2];gap_xy=np.linalg.norm(ray,axis=1);gap=np.linalg.norm(pts[b]-pts[a],axis=1)
        keep=(gap_xy>=16e-6)&(h[a]>=1e-6)&(h[b]>=1e-6)&(h[a]+h[b]>=gap)&(src[a]!=src[b])
        a,b,ray,gap_xy,gap=a[keep],b[keep],ray[keep],gap_xy[keep],gap[keep]
        count=len(a)
        u=ray/np.maximum(gap_xy[:,None],1e-30)
        facing_a=np.sum(norm[a]*u,axis=1);facing_b=-np.sum(norm[b]*u,axis=1)
        keep=(facing_a>.5)&(facing_b>.5)
        a,b,gap,fa,fb=a[keep],b[keep],gap[keep],facing_a[keep],facing_b[keep]
        outer=(areas[loop[a]]>0)&(areas[loop[b]]>0);facing=len(a)
        # A resolvable open corridor has free space around the chord centreline.
        # Radius 7 um is less than half our smallest resolvable gap (16 um).
        points=cKDTree(np.unique(tris.reshape(-1,2),axis=0))
        free=points.query(.5*(pts[a,:2]+pts[b,:2]))[0]>7e-6
        for t in (.32,.68):
            free &= points.query((1-t)*pts[a,:2]+t*pts[b,:2])[0]>4.8e-6
        a,b,gap,fa,fb,outer=a[free],b[free],gap[free],fa[free],fb[free],outer[free]
        print(idx,sign,'wet pair/facing/resolved corridor',count,facing,len(a),flush=True)
        aperture=0;hole=0;subthreshold=0
        # Natural facing pair of disjoint wet lips only, avoiding multiple samples
        # of the same neck by deduplicating local material donor neighborhoods later.
        possible=[]
        for A,B,g,fa,fb,is_outer in zip(a,b,gap,fa,fb,outer):
            if segment_covered(tris,tree,rad,pts[A,:2],pts[B,:2]):continue
            if not is_outer:hole+=1;continue
            aperture+=1
            projected_h=h[A]*fa+h[B]*fb
            if projected_h<=g:subthreshold+=1;continue
            neck=min(.5*g,np.sqrt((projected_h-g)*g/2))
            if neck<4e-6:continue
            want=np.pi*neck**2*g+2*np.pi*neck**3/3
            # Contact volume is taken on each lip by native wet graph reach from
            # its own material vertex within one aperture. Disallow overlapping donors,
            # which instead describe the same surface wetting itself in a concavity.
            donors=[]
            for j in (A,B):
                ids=np.asarray(mat.tree.query_ball_point(pts[j,:2],max(g,2*neck)),int)
                ids=ids[(V[s,ids]>0)&(depth[s,ids]>=1e-6)]
                emit=component(q[s]['graph'],ids,src[j])
                if len(emit)==0 or V[s,emit].sum()<.5*want:break
                donors.append(emit)
            if len(donors)<2 or np.intersect1d(*donors).size:continue
            possible.append(dict(side=sign,a_m=pts[A].tolist(),b_m=pts[B].tolist(),material_a=int(src[A]),
                material_b=int(src[B]),gap_um=float(g*1e6),depths_um=[float(h[A]*1e6),float(h[B]*1e6)],
                facing_cos=[float(fa),float(fb)],neck_um=float(neck*1e6),candidate_volume_m3=float(want),
                sources=[dict(nodes=k.tolist(),candidate_film_m3=(.5*want*(V[s,k]-P[s,k])/V[s,k].sum()).tolist(),
                  candidate_pool_m3=(.5*want*P[s,k]/V[s,k].sum()).tolist(),pool_id=bid[s,k].tolist()) for k in donors]))
        sides.append(dict(side=sign,wet_reach_pairs=count,facing_native_lips=facing,
                          clear_chords_on_outer_loop=aperture,clear_chords_wet_hole=hole,
                          normal_projection_shortfall=subthreshold,complete_candidates=len(possible)))
        results+=possible
    used=[set(),set()];unique=[]
    for r in sorted(results,key=lambda k:-k['candidate_volume_m3']):
        side=int(r['side']<0);nodes={n for bank in r['sources'] for n in bank['nodes']}
        if used[side]&nodes:continue
        used[side]|=nodes;unique.append(r)
    return dict(index=idx,t_phys_s=row['t_phys_s'],source_geometry=row['geometry_file'],
                native_shell='largest closed positive solid, directed boundary of each true upper/lower graph',
                thickness_test='>=16 um; both lips >=1 um; opposed normals dot >=0.5; exact 2D projected chord in air; '
                               'exterior-connected boundary; disjoint connected wet donors; 4 um minimum neck radius',
                metrics=sides,candidates=unique,accepted_bridge_volume_m3=0.,status='geometric hypotheses awaiting free-surface energy competition' if unique else 'no resolved exposed branch bridge with two disjoint funded wet fronts')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--transport',type=Path,required=True);p.add_argument('--timeline',type=Path,required=True)
    p.add_argument('--indices',type=int,nargs='+',default=[360,370,380]);args=p.parse_args()
    cfg=read(args.transport/'config.json');mat=Material(cfg['patch_spacing_m']);rows=read(args.timeline)['states']
    out=args.transport/'benchmarks';out.mkdir(exist_ok=True)
    for r in rows:
        if r['index'] not in args.indices:continue
        result=test(r,mat,cfg,args.transport);atomic_json(out/f"true_bridges_{r['index']:04d}.json",result)
        print(r['index'],result['metrics'],len(result['candidates']),flush=True)
