"""Track truly exposed two-sided wrapping and partial rim-lens candidates with debit footprints."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from support import *
from gaps import native_surface
from local_support import component

def field(x,q,n):
    V=np.zeros((2,n));P=np.zeros_like(V);pid=np.zeros((2,n),'i4')
    for sgn in [1,-1]:
        side=int(sgn<0);ids=x['film_side']==sgn
        V[side,x['film_node'][ids]]=x['film_volume_m3'][ids]
        off=x['pool_source_offsets']
        for k in np.flatnonzero(x['pool_side']==sgn):
            sl=slice(off[k],off[k+1]);nodes=x['pool_source_node'][sl]
            np.add.at(P[side],nodes,x['pool_source_volume_m3'][sl]);pid[side,nodes]=x['pool_id'][k]
    V+=P
    depth=np.stack([np.divide(v,l['area'],out=np.zeros(n),where=l['area']>0) for v,l in zip(V,q)])
    return V,P,pid,depth

def candidates(sup,rims,depth,water,amount,pid,rough):
    m=sup.mat;q=sup.side_surfaces;xyz,member,solid=rims
    _,u=np.unique(np.rint(xyz[:,:2]/2e-6).astype('i4'),axis=0,return_index=True)
    xyz=xyz[u];member=member[u]
    wet=np.flatnonzero(np.min(depth[:,member],axis=0)>=rough)
    if not len(wet):return [],0
    combined=np.flatnonzero(q[0]['live']&q[1]['live'])
    tree=cKDTree(m.xy[combined]);rimtree=cKDTree(xyz[:,:2])
    pairs=rimtree.query_ball_point(xyz[wet,:2],160e-6)
    a=np.repeat(wet,[len(t) for t in pairs]);b=np.concatenate(pairs)
    delta=xyz[b,:2]-xyz[a,:2];gap=np.linalg.norm(delta,axis=1)
    across=delta/np.maximum(gap[:,None],1e-16)
    select=(gap>=16e-6)&(member[a]!=member[b])
    for offset in [12e-6,24e-6]:
        idx=np.flatnonzero(select)
        pa=xyz[a[idx],:2]-offset*across[idx];pb=xyz[b[idx],:2]+offset*across[idx]
        select[idx] &= (solid.query(pa)[0]>6e-6)&(solid.query(pb)[0]>6e-6)
    a,b,gap,across=a[select],b[select],gap[select],across[select]
    if not len(a):return [],0
    # Group practically coincident ray tests against the same material resolution element.
    # Each retained ray still obeys every open-air and wet-material condition independently.
    key=np.column_stack((member[a],np.round(xyz[b,0]/8e-6).astype(int),np.round(xyz[b,1]/8e-6).astype(int)))
    _,idx=np.unique(key,axis=0,return_index=True);a,b,gap,across=a[idx],b[idx],gap[idx],across[idx]
    points=np.union1d(a,b);neigh=tree.query_ball_point(xyz[points,:2],25e-6)
    normal=np.zeros((len(xyz),2))
    for p,neighbors in zip(points,neigh):
        if len(neighbors):
            s=combined[neighbors];normal[p]=xyz[p,:2]-np.average(m.xy[s],axis=0,weights=q[0]['projection'][s]+1e-30)
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1.e-20)
    select=(np.sum(normal[a]*across,axis=1)<-.55)&(np.sum(normal[b]*across,axis=1)>.55)
    a,b,gap,across=a[select],b[select],gap[select],across[select]
    possible=[]
    for ia,ib,width,direction in zip(a,b,gap,across):
        n=max(3,int(np.ceil(width/8e-6))+1);t=np.linspace(0,1,n)
        pa=xyz[ia,:2];pb=xyz[ib,:2];samples=pa+(pb-pa)*t[:,None]
        distance,c=tree.query(samples);line=combined[c]
        line[0]=member[ia];line[-1]=member[ib]
        if distance.max()>6e-6 or solid.query(samples)[0].max()>6e-6:continue
        wetline=np.min(depth[:,line],axis=0)>=rough
        end=int(np.flatnonzero(~wetline)[0]) if not wetline.all() else n
        if end==0:continue
        full=end==n
        length=width if full else min(.5*width,t[max(0,end-1)]*width)
        if not full and length<min(24e-6,width*.27):continue
        center=pa+.5*length*direction;axis=np.array([-direction[1],direction[0]])
        half_ax=min(width*.5,90e-6)
        nearby=combined[tree.query_ball_point(center,np.hypot(half_ax,length*.5)+10e-6)]
        dr=m.xy[nearby]-center
        hit=nearby[(abs(dr@axis)<=half_ax)&(abs(dr@direction)<=length*.5+5e-6)]
        ids=[]
        for s in [0,1]:
            keep=hit[depth[s,hit]>=rough]
            use=component(q[s]['graph'],keep,member[ia])
            if not len(use):break
            if full and member[ib] not in use:break
            ids.append(use)
        if len(ids)!=2:continue
        vup,vlo=[float(water[s,p].sum()) for s,p in enumerate(ids)]
        pvol=[float(amount[s,p].sum()) for s,p in enumerate(ids)]
        z=float(.5*(xyz[ia,2]+xyz[ib,2])) if full else float(xyz[ia,2])
        possible.append(dict(kind=2 if full else 1,width_m=float(width),wet_width_m=float(length),
                center_m=np.r_[center,z],axis_xy=axis,across_xy=direction,
                rim_a_m=xyz[ia],rim_b_m=xyz[ib],rim_node_a=int(member[ia]),rim_node_b=int(member[ib]),
                avail=np.array([vup,vlo]),pool=np.array(pvol),nodes=ids,score=vup+vlo))
    return possible,len(a)

def select(possible,old,next_id,n):
    chosen=[];used=np.zeros((2,n),bool)
    def legal(c):return not any(np.any(used[s,ids]) for s,ids in enumerate(c['nodes']))
    def commit(c,i):
        c['id']=i
        for s,ids in enumerate(c['nodes']):used[s,ids]=True
        chosen.append(c)
    # Give a fully wetted circumference first claim on its two-sided physical
    # sources. Otherwise a persistent early one-edge lens could mask its own
    # transition into a later closed wet strip.
    available_old={prev['id']:prev for prev in old}
    for kind in [2,1]:
        variants=[c for c in possible if c['kind']==kind]
        if not variants:continue
        nearby_variants=cKDTree(np.asarray([c['center_m'][:2] for c in variants]))
        for prev in sorted(list(available_old.values()),key=lambda x:(-int(x['kind']==kind),-x['score'])):
            best=None;best_rating=0.
            indices=sorted(nearby_variants.query_ball_point(prev['center_m'][:2],.9*prev['width_m']))
            for k in indices:
                c=variants[k]
                delta=np.linalg.norm(c['center_m'][:2]-prev['center_m'][:2])
                if delta>.9*min(c['width_m'],prev['width_m']) or not legal(c):continue
                shares=[len(np.intersect1d(a,b,assume_unique=True))/max(1,min(len(a),len(b)))
                        for a,b in zip(c['nodes'],prev['nodes'])]
                if min(shares)<.2:continue
                rating=min(shares)*np.exp(-delta/max(8e-6,.35*prev['width_m']))
                if rating>best_rating:best_rating=rating;best=c
            if best is not None:
                commit(best,prev['id']);available_old.pop(prev['id'],None)
        for c in sorted(variants,key=lambda x:-x['score']):
            if legal(c):
                commit(c,next_id);next_id+=1
    return chosen,next_id

def write(path,row,chosen,V,P,bank):
    data=dict(index=np.int32(row['index']),t_phys_s=np.float64(row['t_phys_s']))
    for k in ['id','kind','rim_node_a','rim_node_b']:
        data['site_id' if k=='id' else k]=np.array([c[k] for c in chosen],dtype='i4')
    for k in ['center_m','rim_a_m','rim_b_m','axis_xy','across_xy','avail','pool']:
        dim=3 if k.endswith('_m') else 2
        data[{'avail':'available_upper_lower_m3','pool':'pool_upper_lower_m3'}.get(k,k)]=np.array([c[k] for c in chosen]).reshape(-1,dim)
    for k in ['width_m','wet_width_m']:data[k]=np.array([c[k] for c in chosen])
    for s,name in enumerate(['upper','lower']):
        rows=[c['nodes'][s] for c in chosen]
        ids=np.concatenate(rows) if rows else np.empty(0,'i4')
        assert len(np.unique(ids))==len(ids)
        data[name+'_offsets']=np.r_[0,np.cumsum([len(z) for z in rows])].astype('i4')
        data[name+'_source_node']=ids.astype('i4');data[name+'_film_volume_m3']=V[s,ids]-P[s,ids]
        data[name+'_pool_volume_m3']=P[s,ids];data[name+'_pool_id']=bank[s,ids]
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**data);temp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--transport',type=Path,default=S3/'run/transport')
    p.add_argument('--timeline',type=Path,default=S3/'run/sunrise/timeline.json')
    p.add_argument('--out',type=Path)
    p.add_argument('--reuse-prefix',type=Path)
    p.add_argument('--wait-input-s',type=float,default=0.)
    p.add_argument('--end',type=int)
    args=p.parse_args();root=args.transport;out=args.out or root/'collars';out.mkdir(exist_ok=True,parents=True)
    cfg=read(root/'config.json');m=Material(cfg['patch_spacing_m']);index=[];prev=[];next_id=1
    import shutil
    rows=read(args.timeline)['states']
    if args.reuse_prefix:
        common=read(args.reuse_prefix/'timeline.json')['states']
        for n,item in enumerate(common):
            assert (rows[n]['index'],rows[n]['t_phys_s'])==(item['index'],item['t_phys_s'])
            # Prefix water trajectories must actually agree, including transported
            # localization on both sides, before reusing a tracked geometry fit.
            file=f"state_{item['index']:04d}.npz"
            with np.load(root/'states'/file) as f,np.load(args.reuse_prefix.parent/'states'/file) as g:
                for k in ['film_volume_m3','pool_source_node','pool_source_volume_m3','pool_id']:
                    assert np.array_equal(f[k],g[k])
            shutil.copyfile(args.reuse_prefix/item['file'],out/item['file'])
            index.append(item)
        if common:
            last=common[-1]
            with np.load(out/last['file']) as f:
                for i,id in enumerate(f['site_id']):
                    nodes=[]
                    for side in ['upper','lower']:
                        off=f[side+'_offsets'];nodes.append(f[side+'_source_node'][off[i]:off[i+1]])
                    prev.append(dict(id=int(id),nodes=nodes,kind=int(f['kind'][i]),score=float(f['available_upper_lower_m3'][i].sum()),
                                     width_m=float(f['width_m'][i]),center_m=f['center_m'][i]))
            next_id=1+max((s for k in index for field in ['full_ids','partial_ids'] for s in k[field]),default=0)
        rows=rows[len(index):]
    def stream():
        cursor=len(index)
        last=time.monotonic()
        while True:
            available=read(args.timeline)['states']
            if cursor<len(available):
                row=available[cursor];path=root/'states'/f"state_{row['index']:04d}.npz"
                if path.exists():
                    yield row
                    cursor+=1;last=time.monotonic()
                    if row['index']==args.end:return
                    continue
            if not args.wait_input_s:return
            if time.monotonic()-last>args.wait_input_s:raise TimeoutError('contact source timeline')
            time.sleep(1)
    for row in stream():
        ix=row['index'];x=np.load(root/'states'/f'state_{ix:04d}.npz')
        chosen=[];tested=0
        if row['melt_fraction']>0.:
            sup=Support(m,row,cfg);V,P,pid,h=field(x,sup.side_surfaces,m.n)
            potential,tested=candidates(sup,native_surface(D4/row['geometry_file']),h,V,P,pid,cfg['roughness_resolution_m'])
            chosen,next_id=select(potential,prev,next_id,m.n)
        else:
            V=P=pid=np.zeros((2,m.n))
        file=f"contacts_{ix:04d}.npz";write(out/file,row,chosen,V,P,pid)
        index.append(dict(index=ix,t_phys_s=row['t_phys_s'],file=file,tested_open_sections=tested,
                          full_ids=[c['id'] for c in chosen if c['kind']==2],partial_ids=[c['id'] for c in chosen if c['kind']==1]))
        prev=chosen
        atomic_json(out/'timeline.json',dict(states=index,legend={'1':'one-rim lens','2':'two-rim connected wet strip'}))
        if ix in [18,38,58]:print(ix,index[-1],flush=True)
if __name__=='__main__':main()
