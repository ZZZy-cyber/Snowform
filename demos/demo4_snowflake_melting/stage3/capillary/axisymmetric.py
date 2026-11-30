"""Volume-constrained Young energy on surfaces of revolution, using SI dimensions."""
import numpy as np
from scipy.optimize import minimize_scalar,minimize

GAMMA=.0756
THETA=np.deg2rad(12.)
RHO=999.84


def revolve(z,r,n=96):
    """Outward envelope; collapsed poles use one vertex, with no zero-area triangles."""
    pts=[];rings=[];faces=[];sign=[]
    t=np.arange(n)*2*np.pi/n
    for zi,ri in zip(z,r):
        start=len(pts)
        if ri<1e-14:
            pts.append((0.,0.,zi));rings.append(np.array([start]))
        else:
            pts.extend(zip(ri*np.cos(t),ri*np.sin(t),np.full(n,zi)))
            rings.append(np.arange(start,start+n))
    for a,b in zip(rings,rings[1:]):
        if len(a)==1:
            faces.extend(zip(np.full(n,a[0]),np.roll(b,-1),b))
        elif len(b)==1:
            faces.extend(zip(a,np.roll(a,-1),np.full(n,b[0])))
        else:
            faces.extend(zip(a,np.roll(a,-1),b));faces.extend(zip(np.roll(a,-1),np.roll(b,-1),b))
    return np.asarray(pts),np.asarray(faces,'i4'),rings


def disks(v,f,rings,bottom=True,top=False):
    contacts=[]
    for which,flag in ((0,bottom),(-1,top)):
        ri=rings[which]
        if not flag or len(ri)==1:continue
        c=len(v);v=np.vstack([v,v[ri].mean(0)])
        adj=np.roll(ri,-1)
        contacts.extend(zip(np.full(len(ri),c),adj if which==0 else ri,ri if which==0 else adj))
    return v,f,np.array(contacts,'i4').reshape(-1,3)


def measures(v,air,solid):
    f=np.vstack([air,solid])
    p=v[f]
    av=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    area=.5*np.linalg.norm(av,axis=1)
    V=np.sum(np.einsum('ij,ij->i',p[:,0],av))/6
    return float(V),float(area[:len(air)].sum()),float(area[len(air):].sum())


def fit_volume(v,air,solid,V):
    raw=measures(v,air,solid)[0]
    if raw<=0:raise ValueError('Reversed or empty liquid region')
    return v*(V/raw)**(1/3)


def cap(V,theta_ref=THETA,n=96):
    def shape(theta):
        u=np.linspace(0,theta,max(12,n//3)+1)[::-1]
        r=np.sin(u); z=np.cos(u)-np.cos(theta)
        v,air,rings=revolve(z,r,n)
        v,air,contact=disks(v,air,rings)
        v=fit_volume(v,air,contact,V)
        return v,air,contact
    def energy(theta):
        v,f,c=shape(theta)
        _,a,w=measures(v,f,c)
        return (a-np.cos(theta_ref)*w)/V**(2/3)
    result=minimize_scalar(energy,bounds=(.02,.8),method='bounded',options={'xatol':1e-9})
    return (*shape(result.x),float(np.rad2deg(result.x)))


def free_drop(V,n=96):
    u=np.linspace(-np.pi/2,np.pi/2,n//2+1)
    v,f,_=revolve(np.sin(u),np.cos(u),n)
    c=np.empty((0,3),'i4')
    def trial(a):
        return fit_volume(v*[1.,1.,a],f,c,V)
    result=minimize_scalar(lambda a:measures(trial(a),f,c)[1]/V**(2/3),
                           bounds=(.4,2.),method='bounded')
    return trial(result.x),f,c,float(result.x)


def barrel(V,R,n=96):
    # Solve a free axial contact length and an even polynomial meridian on
    # a solid cylinder. Quadratic volume constraint eliminates its amplitude.
    u=np.linspace(-1,1,n//2+1)
    area_factor=.5*n*np.sin(2*np.pi/n)
    def geom(a,build=False):
        L=R*np.exp(a[0])
        z=u*L
        f=(1.-u*u)*np.exp(a[1]*u*u+a[2]*u**4+a[3]*u**6)
        dz=np.diff(z)
        c2=area_factor*np.sum(dz*(f[:-1]**2+f[:-1]*f[1:]+f[1:]**2)/3)
        c1=area_factor*R*np.sum(dz*(f[:-1]+f[1:]))
        amp=2*V/(c1+np.sqrt(c1*c1+4*c2*V))
        r=R+amp*f
        if build: return z,r
        ring_edge=2*np.sin(np.pi/n); ap=np.cos(np.pi/n)
        A=n*ring_edge*np.sum(.5*(r[:-1]+r[1:])*np.hypot(dz,ap*np.diff(r)))
        B=n*ring_edge*R*2*L
        return (A-np.cos(THETA)*B)/V**(2/3)
    res=minimize(geom,[1.8,0,0,0],method='L-BFGS-B',bounds=[(-1,5),(-3,3),(-3,3),(-3,3)],
                 options={'ftol':1e-14,'maxiter':250})
    z,r=geom(res.x,True)
    v,air,outer=revolve(z,r,n)
    # Cylinder contact rolls back down from the terminal to the initial ring.
    low,high=outer[0],outer[-1]
    solid=np.vstack([np.column_stack([low,high,np.roll(low,-1)]),
                     np.column_stack([np.roll(low,-1),high,np.roll(high,-1)])]).astype('i4')
    angle=np.rad2deg(np.arctan((r[-2]-r[-1])/(z[-1]-z[-2])))
    return v,air,solid,dict(apparent_contact_angle_deg=angle,half_length_m=z[-1],
                            max_radius_m=r.max(),cylinder_radius_m=R,optimizer_success=bool(res.success))


def bridge(V,gap,n=96):
    u=np.linspace(-1,1,n//2+1); z=u*gap/2; factor=.5*n*np.sin(2*np.pi/n)
    def geom(a,build=False):
        # A logarithmic radial profile keeps a positive neck while its
        # gradients steepen towards two strongly wetting end faces.
        r=np.exp(a[0]*u*u+a[1]*u**4+a[2]*u**8+a[3]*u**16)
        raw=factor*np.dot(np.diff(z),r[:-1]**2+r[1:]**2+r[:-1]*r[1:])/3
        r*=np.sqrt(V/raw)
        if build:return r
        A=n*np.sin(np.pi/n)*np.sum((r[1:]+r[:-1])*np.hypot(np.diff(z),np.cos(np.pi/n)*np.diff(r)))
        B=factor*(r[0]**2+r[-1]**2)
        return (A-np.cos(THETA)*B)/V**(2/3)
    res=minimize(geom,[.2,.05,.04,.02],method='L-BFGS-B',bounds=[(-1.2,1.3)]*4,
                 options={'ftol':1e-14,'maxiter':300})
    r=geom(res.x,True);v,f,rings=revolve(z,r,n);v,f,c=disks(v,f,rings,True,True)
    angle=np.rad2deg(np.arctan2(z[-1]-z[-2],r[-1]-r[-2]))
    return v,f,c,dict(contact_angle_first_segment_deg=angle,neck_radius_m=r.min(),wet_radius_m=r[-1],
                      gap_m=gap,optimizer_success=bool(res.success))


def cassini(V,neck,n=96):
    # Cassini meridians connect the first finite neck to the constrained
    # single-sphere equilibrium. 'neck' = focal distance / Cassini scale.
    a=neck;b=1.
    u=np.linspace(-np.pi/2,np.pi/2,n+1)
    z=np.sin(u)*np.sqrt(a*a+b*b)
    r=np.sqrt(np.maximum(0,np.sqrt(b**4+4*a*a*z*z)-a*a-z*z))
    r[[0,-1]]=0.
    v,f,_=revolve(z,r,n);c=np.empty((0,3),'i4')
    return fit_volume(v,f,c,V),f,c
