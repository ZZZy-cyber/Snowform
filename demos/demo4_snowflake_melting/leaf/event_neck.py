"""Axisymmetric, volume-constrained capillary-mode relaxation after two physical free surfaces meet.

The reduced model resolves a rounded throat with spherical curvature smoothing of two
measured lobes. Late in relaxation the constriction loses its local minimum and only
a cross-section remains. It is not then meaningful to assign it a literal neck radius.
"""
import numpy as np
import manifold3d as mf
from scipy.optimize import brentq,minimize
from scipy.special import roots_legendre,eval_legendre

def lobe_surface(parcel):
    c=np.asarray(parcel['lobe_centers_world_m'])*1e3
    r=np.asarray(parcel['lobe_radii_m'])*1e3
    pins=np.asarray(parcel['support_points_world_m'])*1e3
    final=np.asarray(parcel['two_rim_center_world_m'])*1e3
    target=parcel['volume_m3']*1e9; q=parcel['normalized_neck_radius']
    axis=c[1]-c[0];d=np.linalg.norm(axis);axis/=d
    s=(d*d+r[0]**2-r[1]**2)/(2*d);origin=c[0]+s*axis
    if q==0:
        bodies=[mf.Manifold.sphere(rad,192).translate(center) for rad,center in zip(r,c)]
        return bodies[0]+bodies[1],dict(meridional_regime='first geometric contact',neck_driver_m=0.)
    # Coordinates in mm keep SLSQP and native CSG tolerances on the same physical scale.
    u,w=roots_legendre(320); l=np.arange(161);P=eval_legendre(l[:,None],u)
    rad0=np.max([x*u+np.sqrt(np.maximum(0.,rad**2-x*x*(1-u*u))) for x,rad in zip([-s,d-s],r)],axis=0)
    coeff=(l+.5)*(P@(w*rad0));P0=eval_legendre(l,0.)
    req=(3*target/(4*np.pi))**(1/3)
    def modes(t):
        a=coeff*np.exp(-l*(l+1)*t)
        rr=a@P
        a*=(target/(2*np.pi/3*np.sum(w*rr**3)))**(1/3)
        return a
    # The inertial neck law gives the early narrow constriction. A sphere's
    # final equatorial section has radius Req, larger than the smaller original
    # lobe. Smooth matching enters only as finite-amplitude lobe modes decay.
    want=parcel['neck_radius_m']*1e3+(req-r.min())*q**4
    t=brentq(lambda x:modes(x)@P0-want,0.,50.)
    a=modes(t);phi=np.linspace(0,np.pi,241);mu=np.cos(phi);rad=np.polynomial.legendre.legval(mu,a)
    profile=np.c_[rad*np.sin(phi),rad*mu];profile[[0,-1],0]=0.
    cross=mf.CrossSection([profile[::-1].copy()]);shape=mf.Manifold.revolve(cross,144)
    if shape.is_empty():raise ValueError('Invalid meridional area')
    e1=np.cross(axis,[0.,0.,1.]);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    xyz=np.column_stack((e1,e2,axis))
    def contact_slack(pos):
        directions=pins-pos;ds=np.linalg.norm(directions,axis=1);ax=directions@axis/ds
        return np.polynomial.legendre.legval(ax,a)-ds
    ini=(1-q)*origin+q*final
    sol=minimize(lambda pos:pos[2],ini,jac=lambda pos:np.array([0,0,1.]),
                 constraints=[dict(type='ineq',fun=contact_slack)],method='SLSQP',options={'ftol':2e-12,'maxiter':180})
    if min(contact_slack(sol.x))< -3e-6:raise ValueError(('two physical supports cannot bear relaxed shape',q,sol.message,contact_slack(sol.x)))
    transform=np.c_[xyz,sol.x];shape=shape.transform(transform)
    # Distinguish a true meridional throat from the depth of a convex common body.
    rho=profile[:,0];mins=np.flatnonzero((rho[1:-1]<rho[:-2])&(rho[1:-1]<=rho[2:]))+1
    return shape,dict(meridional_regime='two lobes with a neck' if len(mins) else 'single convex meridian',
                          measured_neck_m=float(np.min(rho[mins])/1000) if len(mins) else None,
                          neck_driver_m=parcel['neck_radius_m'],throat_plane_radius_m=want/1000,mode_relaxation=t,
                          native_rim_clearance_before_obstacle_csg_m=(contact_slack(sol.x)*.001).tolist(),
                          model='volume-normalized spherical curvature modes and two measured unilateral contact constraints')
