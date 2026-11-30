"""Tapered abrasion grooves on the two original faces adjacent to the chipped corner.
All distances are in metres. Refine the optical mesh only where the grooves are resolved.
"""
import numpy as np
from configuration import CHIPPED,OUT
from specimen import SHEAR,INVERSE
# Face, quadratic curve control points (mm), full width and peak depth (mm).
MARKS=(
 ('top',((21.8,-20.1),(19.7,-19.4),(15.7,-17.0)),.27,.070),
 ('top',((21.4,-19.7),(20.7,-17.4),(18.8,-15.4)),.19,.046),
 ('top',((19.9,-21.4),(18.2,-21.2),(16.6,-20.5)),.14,.032),
 ('front',((19.35,23.0),(17.9,21.2),(14.6,18.9)),.24,.062),
 ('front',((19.0,22.0),(17.9,20.3),(17.3,18.7)),.16,.039),
)
def reference(q,face):
    q=q.reshape(-1,2)
    p=np.column_stack((q,np.full(len(q),.025))) if face=='top' else np.column_stack((q[:,0],np.full(len(q),-.025),q[:,1]))
    relief=.00016*np.sin(p@[145,64,92])*np.cos(p@[82,-117,69])
    if face=='top':p[:,2]+=relief
    else:p[:,1]-=relief
    return p@SHEAR.T

def profile(v,com):
    original=(v+com)@INVERSE.T;disp=np.zeros_like(v)
    for face,controls,width,depth in MARKS:
        q=original[:,[0,1] if face=='top' else [0,2]]
        a,b,c=np.array(controls)*.001
        pnorm=np.array([-.060,-.025,1.]) if face=='top' else np.array([0.,-1.,0.]);pnorm/=np.linalg.norm(pnorm)
        signed=np.einsum('ij,j->i',reference(q,face)-(v+com),pnorm)
        sel=((q>=np.minimum.reduce([a,b,c])-.0003)&(q<=np.maximum.reduce([a,b,c])+.0003)).all(1)&(abs(signed)<.00018)
        if not np.any(sel):continue
        xy=q[sel];t=np.clip((xy-a)@(c-a)/np.dot(c-a,c-a),0,1);curve2=2*(a-2*b+c)
        for _ in range(3):
            curve=(1-t[:,None])**2*a+2*(1-t[:,None])*t[:,None]*b+t[:,None]**2*c
            tangent=2*((1-t[:,None])*(b-a)+t[:,None]*(c-b))
            t=np.clip(t-((curve-xy)*tangent).sum(1)/((tangent*tangent).sum(1)+(curve-xy)@curve2),0,1)
        curve=(1-t[:,None])**2*a+2*(1-t[:,None])*t[:,None]*b+t[:,None]**2*c
        u=np.minimum(1,np.linalg.norm(xy-curve,axis=1)/(.0005*width))
        depth_m=depth*.001*np.sin(np.pi*t)**.7*(.5+.5*np.cos(np.pi*u))
        remaining=np.maximum(0,depth_m-np.maximum(0,signed[sel]))
        disp[sel]-=remaining[:,None]*pnorm
    return disp

def refine(v,f,mi,mo,com,pitch=.000065,regions=None,displace=None):
    v=np.asarray(v,dtype='d');f=np.asarray(f,dtype='i');mi=np.asarray(mi);mo=np.asarray(mo)
    boxes=[]
    for face,points,*_ in MARKS:
        p=reference(np.array(points)*.001,face)-com
        boxes.append((p.min(0)-.00032,p.max(0)+.00032))
    if regions is not None:boxes=regions
    for _ in range(11):
        tri=v[f];lo=tri.min(1);hi=tri.max(1);near=np.zeros(len(f),bool)
        for a,b in boxes:near|=((hi>=a)&(lo<=b)).all(1)
        if not near.any():break
        edges=np.sort(np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1),axis=2)
        cand=edges[near].reshape(-1,2)
        cand=cand[np.linalg.norm(v[cand[:,0]]-v[cand[:,1]],axis=1)>pitch]
        if not len(cand):break
        unique=np.unique(cand,axis=0)
        key=unique[:,0].astype('int64')*len(v)+unique[:,1];allkeys=edges[:,:,0].astype('int64')*len(v)+edges[:,:,1]
        pos=np.searchsorted(key,allkeys).clip(0,len(key)-1);flags=key[pos]==allkeys
        midpoint=pos+len(v);v=np.vstack((v,v[unique].mean(1)))
        code=flags@np.array([1,2,4]);faces=[];inside=[];outside=[]
        def emit(sel,indices):
            buf=np.column_stack((f[sel],midpoint[sel]))
            for idx in indices:
                faces.append(buf[:,idx]);inside.append(mi[sel]);outside.append(mo[sel])
        emit(code==0,[(0,1,2)])
        emit(code==7,[(0,3,5),(3,1,4),(5,4,2),(3,4,5)])
        for k in range(3):
            a=k;b=(k+1)%3;c=(k+2)%3
            emit(code==(1<<k),[(a,3+a,c),(3+a,b,c)])
            emit(code==((1<<a)|(1<<b)),[(3+a,b,3+b),(a,3+a,c),(3+a,3+b,c)])
        f=np.vstack(faces);mi=np.concatenate(inside);mo=np.concatenate(outside)
    return (v+profile(v,com) if displace is None else displace(v)),f,mi,mo

def optical_surface(state):
    from configuration import CHISELED
    if not CHIPPED or CHISELED:return state
    g=dict(state);select=g['inside']==3
    f=g['f'][select];ids,local_f=np.unique(f,return_inverse=True)
    r,c=g['rotation'],g['center'];local=(g['v'][ids]-c)@r
    path=OUT/'rigid_model.txt';com=np.loadtxt(path)[:3]
    v,f,mi,mo=refine(local,local_f.reshape(-1,3),g['inside'][select],g['outside'][select],com)
    g.update(v=np.vstack((g['v'],v@r.T+c)).astype('f'),f=np.vstack((g['f'][~select],f+len(g['v']))).astype('i'),
        inside=np.r_[g['inside'][~select],mi],outside=np.r_[g['outside'][~select],mo])
    return g
