"""Wavelength-resolved dielectric transport. Lengths in m, wavelengths in nm."""
from pathlib import Path
import json
import numpy as np

DATA=Path(__file__).resolve().parent/'data'
from configuration import ROOT,OUT
AIR,GLASS,WATER,ICE,BUBBLE,STONE=range(6)
NAMES=['Air','Glass','LiquidWater','Ice','AirBubble','MatteReceiver']
ice=np.loadtxt(DATA/'ice_nk.txt')
glass=np.loadtxt(DATA/'glass_k.txt')
water=np.loadtxt(DATA/'water_k.txt')
cie=np.loadtxt(DATA/'cie_xyz.csv',delimiter=',')
day=np.loadtxt(DATA/'d65.csv',delimiter=',')
XYZ_TO_RGB=np.array([[3.2404542,-1.5371385,-.4985314],[-.969266,1.8760108,.041556],[.0556434,-.2040259,1.0572252]])

def coefficients(nm,temp=22,rho=998):
    u=np.asarray(nm)*.001
    if np.any((u<.38)|(u>.7800001)):raise ValueError('supported range is 380-780 nm')
    w=u/.589;r=rho/1000;t=(temp+273.15)/273.15
    a=r*(.244257733+.00974634476*r-.00373234996*t+.000268678472*w*w*t+
         .00158920570/w**2+.00245934259/(w*w-.2292020**2)+.900704920/(w*w-5.4329374**2)-.0166626219*r*r)
    g=1+sum(b*u*u/(u*u-c) for b,c in [(1.03961212,.00600069867),(.231792344,.0200179144),(1.01046945,103.560653)])
    air=np.full_like(u,1.00027,dtype=float)
    n=np.stack([air,np.sqrt(g),np.sqrt((1+2*a)/(1-a)),np.interp(u,ice[:,0],ice[:,1]),air])
    alpha=4*np.pi/(u*1e-6)*np.stack([0*air,np.interp(u,*glass.T),np.interp(u,*water.T),np.interp(u,ice[:,0],ice[:,2]),0*air])
    return n,alpha

def encounter(d,normal,n1,n2):
    """normal points into incident medium. Unit vectors may be batched."""
    c=np.clip(-np.sum(d*normal,axis=-1),0,1)
    eta=np.asarray(n1)/n2
    sine2=eta**2*(1-c*c)
    ct=np.sqrt(np.maximum(0,1-sine2))
    reflect=d+2*c[...,None]*normal
    transmit=eta[...,None]*d+(eta*c-ct)[...,None]*normal
    rs=(n1*c-n2*ct)/np.maximum(n1*c+n2*ct,1e-30)
    rp=(n1*ct-n2*c)/np.maximum(n1*ct+n2*c,1e-30)
    return reflect,transmit,np.where(sine2>=1,1.,(rs*rs+rp*rp)/2)

def color_weights(nm):
    xyz=np.stack([np.interp(nm,cie[:,0],col) for col in cie[:,1:].T],axis=-1)
    return xyz@XYZ_TO_RGB.T

def bench():
    n,_=coefficients(550)
    a,g,w,i=n[:4]
    normal=np.array([0.,0.,1.])
    def ray(theta): return np.array([np.sin(theta),0,-np.cos(theta)])
    theta=np.deg2rad(40);d=ray(theta)
    _,t,_=encounter(d,normal,a,g)
    _,q,_=encounter(t,normal,g,a)
    r=np.arcsin(a/g*np.sin(theta))
    lateral=.005*(d[0]/-d[2]-t[0]/-t[2])*np.cos(theta)
    exact=.005*np.sin(theta-r)/np.cos(r)
    apex=np.deg2rad(45);prism=[]
    for nm in (400,550,700):
        ns,_=coefficients(nm)
        incidence=np.arcsin(ns[GLASS]/a*np.sin(apex/2))
        _,t,_=encounter(ray(incidence),normal,a,ns[GLASS])
        out_normal=ray(apex)*-1
        # Exit-surface normal facing the incident medium.
        out_normal=np.array([-np.sin(apex),0,np.cos(apex)])
        _,q,_=encounter(t,out_normal,ns[GLASS],a)
        dev=np.rad2deg(incidence-np.arctan2(q[0],-q[2]))
        prism.append([nm,dev,np.rad2deg(2*incidence-apex)])
    radius=.03;x=radius*.001
    normal_sphere=np.array([x/radius,0,np.sqrt(1-(x/radius)**2)])
    _,t,_=encounter(ray(0),normal_sphere,a,w)
    focus=x*t[2]/t[0]+radius*(1-normal_sphere[2])
    f_exact=radius*w/(w-a)
    _,_,ra=encounter(ray(0),normal,a,i);_,_,rw=encounter(ray(0),normal,w,i)
    _,_,tir=encounter(ray(np.deg2rad(60)),normal,g,a)
    nm=np.arange(380.,781.)
    rgb=np.trapezoid(color_weights(nm)*np.interp(nm,*day.T)[:,None],nm,axis=0);rgb/=rgb[1]
    values=dict(plate_direction_error=float(np.linalg.norm(q*0+encounter(encounter(d,normal,a,g)[1],normal,g,a)[1]-d)),
                plate_shift_m=lateral,plate_shift_error_m=abs(lateral-exact),prism_nm_deg_reference=prism,
                focus_m=focus,paraxial_focus_m=f_exact,ice_air_R=float(ra),ice_water_R=float(rw),tir=float(tir),D65_linear_sRGB=rgb.tolist())
    assert values['plate_direction_error']<1e-12 and abs(lateral-exact)<1e-12
    assert max(abs(row[1]-row[2]) for row in prism)<1e-10 and prism[0][1]>prism[-1][1]
    assert abs(focus/f_exact-1)<1e-5 and rw<ra and tir==1 and max(abs(rgb-1))<.002
    (OUT/'optical_bench.json').write_text(json.dumps(values,indent=2))

if __name__=='__main__':bench()
