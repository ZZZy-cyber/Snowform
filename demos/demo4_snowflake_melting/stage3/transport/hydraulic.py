"""Implicit hydraulic network. Volume is in m³, pressures in Pa, time in s."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from support import lap

def wet_conductance(i,j,V,A,length,shape,mu,adv,rough):
    h=V/A
    a,b=h[i],h[j]
    # Two half-length films in series. New surface can be invaded from one side if
    # a positive macroscopic wet contact angle overcomes the advancing angle.
    p=np.minimum(a,b);q=np.maximum(a,b)
    hann=np.divide(2*a**3*b**3,a**3+b**3,out=np.zeros_like(a),where=(a+b)>0)
    front=(p<rough)&(q>rough+length*np.tan(adv))
    return shape*np.where(front,np.maximum(hann,(q*np.tan(adv)/4)**3),hann)/(3*mu)

def equilibrate(V,A,p0,slope,i,j,G,dt):
    # The backward-Euler solution for pressure, subject to finite available
    # reservoir volume. Dry nodes pin at V=0 rather than supplying negative water.
    pos=G>0
    i,j,G=i[pos],j[pos],G[pos]
    C=A/slope
    L=lap(len(V),i,j,G)
    matrix=sparse.diags(C)+dt*L
    rhs=V+C*p0
    # Solve the linear pressure system. Directed edge transfer
    # subsequently limits total outgoing volume allowing transit through full cells.
    pressure=spsolve(matrix.tocsc(),rhs)
    flow=dt*G*(pressure[i]-pressure[j])
    a=np.where(flow>=0,i,j);b=np.where(flow>=0,j,i)
    q=np.abs(flow)
    # Pressure is a scalar head, so the flux graph is acyclic. Descending pressure
    # order lets through-flow consume only water actually present or received.
    order=np.argsort(-pressure,kind='stable')
    edge_order=np.argsort(a,kind='stable')
    dest=b[edge_order];value=q[edge_order]
    starts=np.r_[0,np.cumsum(np.bincount(a,minlength=len(V)))]
    volume=V.copy()
    moved=np.zeros(len(q))
    total_requested=np.bincount(a,q,minlength=len(V))
    for node in order:
        start,end=starts[node:node+2]
        if end==start:continue
        amount=min(total_requested[node],volume[node])
        if amount<=0:continue
        frac=amount/total_requested[node]
        out=value[start:end]*frac
        volume[node]-=amount
        np.add.at(volume,dest[start:end],out)
        moved[edge_order[start:end]]=out
    return np.maximum(volume,0.),float(moved.sum()),pressure,(a,b,moved)

def wet_groups(q,h,cfg):
    # Caps at the advancing line on a patch of physical contact radius r have
    # apex r*tan(theta_A/2); mean thickness is half the apex to leading order.
    R=q['R']; ref=cfg['roughness_resolution_m']
    cap=ref + .5*R*np.tan(np.deg2rad(cfg['advancing_deg'])*.5)
    # Zero-area islands stay in the local film ledger.
    free=np.maximum(h-cap,0)*q['A']
    eligible=free>0
    i,j=q['pi'],q['pj']
    # Pin at a local pressure watershed. Adjacent wet catchments can join if
    # their geodesic-spill height is less than the contact-angle pressure band.
    floor=q['p0']
    low=np.arange(len(floor))
    best=np.zeros(len(floor))
    for a,b in [(i,j),(j,i)]:
        w=(floor[a]-floor[b])/q['dist']
        idx=np.argsort(w,kind='stable')
        accept=(w[idx]>0)&(w[idx]>best[a[idx]])
        a1,b1,w1=a[idx][accept],b[idx][accept],w[idx][accept]
        best[a1]=w1;low[a1]=b1
    for _ in range(32):
        nxt=low[low]
        if np.array_equal(nxt,low):break
        low=nxt
    barrier=np.maximum(floor[i],floor[j])-np.maximum(floor[low[i]],floor[low[j]])
    angle=np.deg2rad([cfg["receding_deg"],cfg['advancing_deg']])
    pin=cfg['gamma_N_m']*(np.sin(angle[1])-np.sin(angle[0]))/np.maximum(R[i],R[j])
    connect=eligible[i]&eligible[j]&((low[i]==low[j])|(barrier<=pin))
    graph=sparse.coo_matrix((np.ones(connect.sum(),bool),(i[connect],j[connect])),shape=(len(h),len(h)))
    _,lab=connected_components(graph,directed=False)
    return free,lab,cap
