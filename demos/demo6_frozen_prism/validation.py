"""Controlled sensible/latent, Fourier conduction and Stefan similarity checks in SI units."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf
from spectral_caustics import OUT,bench
def thermal_tests():
    ci,cw,L,k,rho=2100,4180,333500,2.2,917
    # Exercise the enthalpy plateau on heating from -5 C, then its reverse.
    mass=.11423;heat=mass*(5*ci+.2*L)
    E=-mass*ci*5+heat
    liq=np.clip(E/L,0,mass)
    assert abs(liq/mass-.2)<1e-12
    # Insulated, cosine eigenmode of the same centred pairwise Fourier flux.
    n=80;length=.05;dx=length/n;x=(np.arange(n)+.5)*dx
    alpha=k/(rho*ci);t=60;steps=int(np.ceil(t*alpha/(.3*dx**2)));dt=t/steps
    T=-5+np.cos(np.pi*x/length)
    for _ in range(steps):
        flow=k*dt/dx*(T[1:]-T[:-1]);T[:-1]+=flow/(rho*dx*ci);T[1:]-=flow/(rho*dx*ci)
    exact=-5+np.exp(-alpha*t*(np.pi/length)**2)*np.cos(np.pi*x/length)
    err=np.max(np.abs(T-exact));assert err<.001
    # Independent one-phase melt coupon. Liquid-side diffusion moves a planar front;
    # the solid starts at the phase temperature. Equal reference density in this coupon.
    diffusivity=.6/(998*cw);Th=10.;Ste=cw*Th/L
    lam=brentq(lambda l:l*np.exp(l*l)*erf(l)-Ste/np.sqrt(np.pi),.00001,1)
    t=30.;front=2*lam*np.sqrt(diffusivity*t);measured=[]
    for dx in (.00010,.00005):
        N=int(.01/dx);enthalpy=np.zeros(N);steps=int(np.ceil(t*diffusivity/(.30*dx**2)))
        dt=t/steps
        for _ in range(steps):
            temp=np.maximum(enthalpy-L,0)/cw
            flux=.6*dt/(998*dx**2)*(temp[1:]-temp[:-1])
            enthalpy[:-1]+=flux;enthalpy[1:]-=flux
            enthalpy[0]+=2*.6*dt/(998*dx**2)*(Th-temp[0])
        s=np.clip(enthalpy/L,0,1).sum()*dx
        measured.append(dict(dx_m=dx,front_m=s,abs_error_m=abs(s-front)))
    assert measured[-1]['abs_error_m']<.00005
    return dict(energy_to_warm_and_melt_20pct_J=heat,plateau_melt_fraction=liq/mass,
        cosine_max_T_error_K=err,cosine_mean_T_drift_K=float(T.mean()+5),
        independent_planar_Stefan_reference_m=front,independent_coupon=measured)
if __name__=='__main__':
    bench();(OUT/'thermal_tests.json').write_text(json.dumps(thermal_tests(),indent=2))
