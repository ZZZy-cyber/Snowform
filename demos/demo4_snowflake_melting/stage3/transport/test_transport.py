"""Small deterministic transport tests before the full crystal."""
from pathlib import Path
import numpy as np
from scipy import sparse
from hydraulic import equilibrate,wet_conductance
from support import S3,atomic_json
from solve import remap

def test():
    V=np.array([1.,0.,0.,0.])*1e-14
    i=np.array([0,1]);j=np.array([1,2]);A=np.full(4,1e-8);p0=np.array([20.,0.,-10.,-100.]);slope=np.full(4,2e8)
    v,through,_,_=equilibrate(V,A,p0,slope,i,j,np.full(2,1e-15),.3)
    assert (v>=0).all() and abs(v.sum()-V.sum())<1e-26 and v[3]==0 and v[1]+v[2]>0
    uniform=np.full(4,1.e-15)
    rest,_,_,_=equilibrate(uniform,A,np.zeros(4),slope,i,j,np.full(2,1e-15),30)
    assert np.max(abs(rest-uniform))<1e-24
    # No teleport to a nearby separate island when the sole local support melts.
    g=sparse.csr_matrix([[0,8e-6,0],[8e-6,0,0],[0,0,0.]])
    old=dict(live=np.array([1,1,1],bool),graph=g)
    v=np.array([1.,0.,2.])*1e-15;minor=np.zeros(3,bool)
    v,un,free,mapped,d=remap(v,old,dict(live=np.array([0,1,0],bool)),minor,50e-6)
    assert np.allclose(v,[0,1e-15,0],atol=1e-25) and abs(free-2e-15)<1e-26 and d==8e-6
    # Hysteretic contact line: a small isolated thickness cannot run into dry material until
    # its apparent advancing slope exceeds the prescribed limit.
    j0=np.array([1]);i0=np.array([0]);L=np.array([50e-6])
    def conduct(height):return wet_conductance(i0,j0,np.array([height,0.]),np.ones(2),L,np.ones(1),.00179,np.deg2rad(16),1.5e-6)[0]
    assert conduct(2e-6)==0 and conduct(20e-6)>0
    # Uniform mobility and a watertight pair give an exact exponential relaxation.
    errors=[]
    vol0=np.array([1.4e-14,.6e-14]);area=np.array([1e-8,1e-8]);stiff=np.array([1e7,1e7])
    rate=1.e-15
    exact=np.mean(vol0)+(vol0-np.mean(vol0))*np.exp(-2*rate*stiff/area)
    for nstep in [4,8,16,32]:
        v=vol0.copy()
        for _ in range(nstep):
            v,_,_,_=equilibrate(v,area,np.zeros(2),stiff,i0,j0,np.array([rate]),1/nstep)
        errors.append(float(abs(v-exact).sum()/vol0.sum()))
    assert all(b<a for a,b in zip(errors,errors[1:])) and errors[-1]<.004 and errors[-1]<.53*errors[-2]
    out=S3/'run/transport/benchmarks';out.mkdir(exist_ok=True,parents=True)
    atomic_json(out/'unit.json',dict(isolated_island_flux_m3=0.,edge_conservative=True,dry_front_pin=True,
                receding_path_m=d,detached_test_volume_m3=free,pressure_rest=True,analytic_pair_relative_L1_at_4_8_16_32_substeps=errors))
if __name__=='__main__':test()
