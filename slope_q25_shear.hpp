// Plane strain, isochoric multiplicative plastic metric A=Cp^{-1}, det A=1.
// Data layout is shared with stage25_q1.py. No mutation for a read-only query.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
namespace snow25 {
struct History { double xx=1.,xz=0.,zz=1.,gamma=0.,diss=0.,cohesion=0.,slope=0.; };
struct Response { double xx,xz,zz,energy; };
inline bool admissible(double J,double frob2){
    return std::isfinite(J) && J>std::max(std::sqrt(std::numeric_limits<double>::epsilon()),
                                          64.*std::numeric_limits<double>::epsilon()*frob2);
}
inline Response deviator(double a,double b,double c,double d,double J,double mu,
                        double bulk_tau,History &p,bool commit,double cohesion_multiplier=1.){
    // [a b; c d] is total F. Kirchhoff stress = mu dev(F A F^T / J).
    const double ax=a*p.xx+b*p.xz,az=a*p.xz+b*p.zz;
    const double cx=c*p.xx+d*p.xz,cz=c*p.xz+d*p.zz;
    double xx=(a*ax+b*az)/J, zz=(c*cx+d*cz)/J, xz=(c*ax+d*az)/J;
    double dev=.5*(xx-zz), half=.5*(xx+zz);
    if(commit){
        const double lim=(p.cohesion*cohesion_multiplier*J+p.slope*std::max(0.,-bulk_tau))/mu;
        const double size2=dev*dev+xz*xz;
        if(size2>lim*lim){
            const double size=std::sqrt(size2), new_half=std::sqrt(1.+lim*lim);
            const double scale=lim/size;
            // The pullback has largest eigenvalue bounded by ||F||_F²/J times
            // the largest returned eigenvalue. Only an ill-conditioned pullback
            // needs an extra cancellation test. Preserve the normal update exactly.
            const double bound=(a*a+b*b+c*c+d*d)/J*(new_half+lim);
            if(bound>1./std::sqrt(128.*std::numeric_limits<double>::epsilon())){
                const double nx=new_half+dev*scale,nz=new_half-dev*scale,nxz=xz*scale;
                const double ax=(d*d*nx-2.*b*d*nxz+b*b*nz)/J;
                const double az=(c*c*nx-2.*a*c*nxz+a*a*nz)/J;
                const double axz=(-c*d*nx+(a*d+b*c)*nxz-a*b*nz)/J;
                const double det=ax*az-axz*axz;
                if(!(ax>0. && az>0. && std::isfinite(det) &&
                     det>64.*std::numeric_limits<double>::epsilon()*(ax*az+axz*axz))){
                    const double bad=std::numeric_limits<double>::quiet_NaN();
                    return {bad,bad,bad,bad};
                }
            }
            p.diss+=mu*(size-lim)*(size+lim)/(std::sqrt(1.+size2)+new_half);
            p.gamma+=std::asinh(size)-std::asinh(lim);
            dev*=scale;xz*=scale;half=new_half;
            xx=half+dev;zz=half-dev;
            p.xx=(d*d*xx-2.*b*d*xz+b*b*zz)/J;
            p.xz=(-c*d*xx+(a*d+b*c)*xz-a*b*zz)/J;
            p.zz=(c*c*xx-2.*a*c*xz+a*a*zz)/J;
            const double renorm=1./std::sqrt(p.xx*p.zz-p.xz*p.xz);
            p.xx*=renorm;p.xz*=renorm;p.zz*=renorm;
        }
    }
    return {mu*dev,mu*xz,-mu*dev,mu*(half-1.)};
}
}
