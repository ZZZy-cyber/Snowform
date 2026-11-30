"""Find opposed, actually wet lips using an open gap and two finite wet-front reaches."""
import numpy as np
from scipy.spatial import cKDTree

def bridges(layers,pools,film,nodal,cfg):
    byid={p['id']:p for p in pools}
    found=[];tested=0;touch=0;miss=0
    for side,q in enumerate(layers):
        ids_map=np.zeros(len(q['area']),'i4')
        for p in pools:
            if p['side']==side:ids_map[p['ids']]=p['id']
        h=np.divide(nodal[side],q['area'],out=np.zeros(len(nodal[side])),where=q['area']>0)
        lip=np.flatnonzero(q['outer']&(ids_map>0)&(h>4e-6))
        if len(lip)<2:continue
        xyz=q['point'];tree=cKDTree(xyz[lip,:2]);solid=cKDTree(xyz[q['live'],:2])
        pairs=tree.query_pairs(90e-6,output_type='ndarray')
        if not len(pairs):continue
        a,b=lip[pairs[:,0]],lip[pairs[:,1]]
        delta=xyz[b]-xyz[a];gap=np.linalg.norm(delta,axis=1)
        # Opposite local wet fronts may meet only when their existing normal coating
        # reaches can fill the measured gap. Two pitch widths bound the resolvable aperture.
        good=(gap>16e-6)&(gap<=h[a]+h[b])&(ids_map[a]!=ids_map[b])
        a,b,gap=a[good],b[good],gap[good]
        tested+=len(a)
        if not len(a):continue
        pts=.5*(xyz[a,:2]+xyz[b,:2])
        clearance=solid.query(pts)[0]
        air=clearance>max(7e-6,2*cfg['roughness_resolution_m'])
        for x in [.32,.68]:
            air &= solid.query((1-x)*xyz[a,:2]+x*xyz[b,:2])[0]>4.8e-6
        a,b,gap,clearance=a[air],b[air],gap[air],clearance[air]
        if not len(a):continue
        # Check the two wet lips face the same air gap: both must be local signed-distance
        # boundaries, not nearby crowns on the same continuous projected facet.
        vec=xyz[b,:2]-xyz[a,:2];ln=np.linalg.norm(vec,axis=1)
        unit=vec/np.maximum(ln[:,None],1e-12)
        innerA=solid.query(xyz[a,:2]-8e-6*unit)[0]
        innerB=solid.query(xyz[b,:2]+8e-6*unit)[0]
        okay=(innerA<6.e-6)&(innerB<6.e-6)
        a,b,gap,clearance=a[okay],b[okay],gap[okay],clearance[okay]
        touch+=len(a)
        # One neck per local connection between the same physical banks; keep the
        # candidate with the greatest observed wet overlap. A second distant contact
        # between identical banks is deferred to shape reconstruction.
        candidates=sorted(zip(a,b,gap,clearance),key=lambda p:-min(h[p[0]]+h[p[1]]-p[2],2*p[3]))
        occupied=set()
        for na,nb,g,cl in candidates:
            ia,ib=int(ids_map[na]),int(ids_map[nb]);pair=tuple(sorted((ia,ib)))
            if pair in occupied:continue
            pa,pb=byid[ia],byid[ib]
            overlap=h[na]+h[nb]-g
            neck=min(g*.5,cl, np.sqrt(max(0.,overlap*g*.5)))
            if neck<4e-6:continue
            # Draw volume only from wet material within the finite contact neighborhood.
            # The neck and its two menisci are a local bank offered to the nonlinear
            # geometry solve. It can return the entire bank to the same two footprints.
            want=np.pi*neck**2*g+2*np.pi*neck**3/3
            take=[]
            for p,node in [(pa,na),(pb,nb)]:
                rr=np.linalg.norm(xyz[p['ids']]-xyz[node],axis=1)
                mask=rr<max(g,2*neck)
                idx=np.flatnonzero(mask)
                budget=p['volumes'][idx].sum()
                take.append((p,idx,float(budget)))
            if min(r[2] for r in take)<want*.5:
                miss+=1;continue
            for p,idx,avail in take:
                p['volumes'][idx]*=1-want*.5/avail
                p['volume']=float(p['volumes'].sum())
            occupied.add(pair)
            # Pair ID is deterministic and persistent as long as both material banks persist.
            ident=pair[0]*100000+pair[1]
            found.append(dict(id=ident,side=1-2*side,a=int(na),b=int(nb),pa=xyz[na],pb=xyz[nb],
                              va=want/2,vb=want/2,v=want,ia=ia,ib=ib))
    return found,dict(wet_reach_pair_candidates=tested,open_gap_contacts=touch,local_bridge_shortfalls=miss)
