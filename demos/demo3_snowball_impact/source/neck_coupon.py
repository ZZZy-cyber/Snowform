"""Stress-free core initiation and irreversible mixed-mode breakup on one isolated ligament."""
import json
import numpy as np
from impact import D, Engine
def run():
    h=.005;density=220.;m=np.array([h**3*density]*2);r=np.array([.002]*2);area=h*h;E=1e6
    p=np.array([[h,E*area/h,area,8900.,.58]])
    params=np.array([h,.32,3450.,13000.,.31,.28,.32,.32,.0,.32,0.,np.log(220/155)])
    a=dict(X=np.array([[-.10,0,1.],[-.10+h,0,1.]]),mass=m,radius=r,edges=np.array([[0,1]],'i4'),bond_props=p,kernel_params=params,dt=1e-7)
    results={}
    for mode,vi in [('rest',[.0,0,0]),('tension',[2.0,0,0]),('mixed',[1.6,1.4,0])]:
        x=a['X'].copy();v=np.array([-np.array(vi),np.array(vi)]);w=np.zeros_like(x);s=Engine(a,x,v,w)
        inertia=(.4*m*r*r)[:,None];C=x.mean(0)
        energy=lambda v,w:float(np.sum(m[:,None]*v*v+inertia*w*w)/2)
        L0=np.sum(m[:,None]*np.cross(x-C,v),axis=0);Ki=energy(v,w);s.advance(.001)
        d=s.b[0,0];work=s.stat[6];target=p[0,2]*p[0,4];L=np.sum(m[:,None]*np.cross(s.x-C,s.v)+inertia*s.w,axis=0)
        residual=energy(s.v,s.w)+s.stat[6:12].sum()-Ki
        if mode=='rest':assert d==0 and abs(residual)<1e-12 and np.linalg.norm(s.v)<1e-10
        else:assert d==1 and abs(work-target)<1e-12 and abs(residual)<.003*Ki
        assert np.linalg.norm(L-L0)<1e-13
        results[mode]=dict(damage=d,fracture_work_J=work,target_fracture_work_J=target,energy_residual_J=residual,
                  angular_momentum_residual_kg_m2_s=float(np.linalg.norm(L-L0)),linear_momentum_residual_Ns=float(np.linalg.norm(m@(s.v-v))))
        s.close()
    (D/'review').mkdir(exist_ok=True)
    (D/'review/neck_coupon.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
