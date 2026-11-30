"""Sub-pixel gap boundary and disjoint donor tests, independent of the surface solver."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from open_bridges import segment_covered
from support import read,atomic_json

def segment_cases():
    # metres. A zero-thickness graze of a chord endpoint is admissible. An interior
    # blocker narrower than a percent of the 16 um aperture must still be detected.
    pa=np.array([0.,0.]);pb=np.array([16e-6,0.])
    a=np.array([[-1,-1],[0,0],[-1,1.]])*1e-6
    b=np.array([[16,0],[17,-1],[17,1.]])*1e-6
    c=np.array([[7.99,-1],[8.01,-1],[8,1.]])*1e-6
    def blocked(ts):
        tri=np.array(ts);center=tri.mean(1)
        return segment_covered(tri,cKDTree(center),np.linalg.norm(tri-center[:,None,:],axis=2).max(),pa,pb)
    assert not blocked([a,b]) and blocked([a,b,c])
    return dict(clear_chord=True,interior_20_nm_obstacle_detected=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--transport',type=Path,required=True);args=p.parse_args()
    root=args.transport;timeline=read(root/'bridges/timeline.json')['states'];eyes=[];max_error=0.
    for row in timeline:
        i=row['index'];data=read(root/'bridges'/row['file'])['sites']
        if not data:continue
        with np.load(root/'states'/f'state_{i:04d}.npz') as f:
            V=np.zeros((2,158614));P=np.zeros_like(V);labels=np.zeros((2,158614),int)
            for side in [0,1]:
                sg=1-2*side;keep=f['film_side']==sg;V[side,f['film_node'][keep]]=f['film_volume_m3'][keep]
                off=f['pool_source_offsets']
                for k in np.flatnonzero(f['pool_side']==sg):
                    a,b=off[k:k+2];u=f['pool_source_node'][a:b]
                    P[side,u]+=f['pool_source_volume_m3'][a:b];labels[side,u]=f['pool_id'][k]
        debits=np.zeros_like(V);draw=np.zeros_like(V)
        for s in data:
            vols=[]
            for side,key in enumerate(['upper','lower']):
                sums=[]
                for end in s[key]:
                    u=np.array(end['source_node']);vf=np.array(end['film_volume_m3']);vp=np.array(end['pool_volume_m3'])
                    ids=np.array(end['pool_id'])
                    assert np.all(ids[vp>0]==labels[side,u[vp>0]])
                    assert (vf>=0).all() and (vp>=0).all()
                    np.add.at(debits[side],u,vf);np.add.at(draw[side],u,vp)
                    sums.append(float(vf.sum()+vp.sum()))
                assert not sums or (len(sums)==2 and abs(sums[0]-sums[1])<1e-27)
                vols.append(sum(sums))
            max_error=max(max_error,abs(sum(vols)-s['total_budget_m3']))
            eyes.append(dict(index=i,site_id=s['site_id'],gap_m=s['gap_m'],total_budget_m3=sum(vols)))
        assert np.max(debits-V)<1e-27 and np.max(draw-P)<1e-27
    assert max_error<1e-27
    result=dict(controls=segment_cases(),time_states=len(timeline),funded_candidate_samples=len(eyes),sites=eyes,
                max_absolute_source_budget_disagreement_m3=max_error)
    atomic_json(root/'benchmarks/bridge_source_audit.json',result)
    print({k:v for k,v in result.items() if k!='sites'})
if __name__=='__main__':main()
