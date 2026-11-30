"""Broadside force, tangential drag and rigid-body angular dynamics in continuous gust layers."""
import numpy as np
from scipy.spatial.transform import Rotation

G=9.80665
RHO_AIR=1.288
MU=1.72e-5
UP=np.array([0.,0.,1.])


def wind(height):
    """Smooth spatial wind sampled as the body crosses coherent atmospheric structures."""
    z=max(0.,height)
    quiet=1-np.exp(-(z/.145)**4)
    return quiet*np.array([
        .077*np.sin(15.5*z+.18)+.023*np.sin(32.*z+1.1),
        .056*np.cos(14.2*z-.62)+.019*np.sin(27.*z-.7),
        .012*np.sin(9.7*z-.31)])


def wrench(body,x,rot,v,omega):
    n=rot[:,2]
    flow=wind(x[2])-v
    normal=flow@n
    tang=flow-normal*n
    speed=np.linalg.norm(flow)
    re=max(1e-3,RHO_AIR*speed*body['diameter_m']/MU)
    cd=.35/np.sqrt(body['area_ratio'])*(1+8/np.sqrt(re))**2
    area=body['projected_area_m2']
    fn=.5*RHO_AIR*cd*area*abs(normal)*normal
    # Edge/skin cross-flow represents lateral resistance of a porous platelet.
    side_area=body['projected_area_edge_m2']+.055*area
    tangent_force=.5*RHO_AIR*cd*side_area*np.linalg.norm(tang)*tang
    force=fn*n+tangent_force - (body['mass_kg']-RHO_AIR*body['volume_m3'])*G*UP

    # Center of pressure migrates upwind when the incidence departs from broadside.
    # Mean restoring moment and rotational drag are reduced-order closures.
    radius=.5*body['diameter_m']
    cp_offset=-.13*radius*tang/max(speed,.025)
    align=np.cross(cp_offset,fn*n)
    ob=rot.T@omega
    spin_drag=10.67*MU*radius**3 + .0015*RHO_AIR*area*radius**2*abs(normal)
    pitch_drag=10.67*MU*radius**3 + .25*RHO_AIR*cd*area*radius**2*abs(normal)
    angular_drag=rot @ (np.array([pitch_drag,pitch_drag,spin_drag])*ob)
    torque=align-angular_drag
    return force,torque


def acceleration(body,x,rot,v,omega):
    F,T=wrench(body,x,rot,v,omega)
    local_omega=rot.T@omega
    I=body['inertia_kg_m2']
    return F/body['mass_kg'],rot @ np.linalg.solve(I,rot.T@T-np.cross(local_omega,I@local_omega))


def integrate(body,state,dt):
    """Lie-group midpoint pose integration, with world spatial angular velocity."""
    x,r,v,w=state
    dv,dw=acceleration(body,x,r,v,w)
    rm=Rotation.from_rotvec(w*dt*.5).as_matrix()@r
    vm=v+dv*dt*.5;wm=w+dw*dt*.5
    a,alpha=acceleration(body,x+v*dt*.5,rm,vm,wm)
    return x+vm*dt,Rotation.from_rotvec(wm*dt).as_matrix()@r,v+a*dt,w+alpha*dt


def approach(body,dt,heading=0.):
    # Initial velocity and attitude represent a snow crystal already airborne.
    r=Rotation.from_euler('zyx',[heading,-18.,14.],degrees=True).as_matrix()
    x=np.array([0.,0.,.78])
    v=np.array([.024,-.036,-.47])
    w=np.array([.42,-.55,7.4])
    t=0.;path=[(t,(x,r,v,w))]
    while x[2]>.002:
        x,r,v,w=integrate(body,(x,r,v,w),dt)
        t+=dt;path.append((t,(x,r,v,w)))
    return path
