#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace snow26 {
struct Site {
    double rho0, solid_volume, lock_volume, alpha_limit, inverse_gap, scale;
};
struct Volume {
    double tau, energy, cauchy_tangent;
};
// Volumetric free energy per reference volume and its first two J derivatives.
// ice volume is fixed in reference coordinates. The second branch appears only
// after elastic compression takes the material below the packing volume.
inline Volume evaluate(double J,double alpha,double K,const Site& p,double logJ){
    if(!(J>p.solid_volume)){
        const double bad=std::numeric_limits<double>::quiet_NaN();
        return {bad,bad,bad};
    }
    const double e=logJ+alpha;
    Volume v{K*e,.5*K*e*e,K*(1.-e)/(J*J)};
    if(J>=p.lock_volume)return v;
    const double x=(p.lock_volume-J)*p.inverse_gap;
    const double air=(J-p.solid_volume)*p.inverse_gap;
    // For vanishing x, evaluate the cubic remainder without cancellation.
    const double phi=x<.001 ? x*x*x*(1./3.+x*(.25+x*(.2+x/6.))) :
        (air<.5 ? -std::log(air) : -std::log1p(-x))-x-.5*x*x;
    v.energy+=K*p.scale*phi;
    v.tau-=J*K*p.scale*p.inverse_gap*x*x/air;
    v.cauchy_tangent+=K*p.scale*p.inverse_gap*p.inverse_gap*x*(2.-x)/(air*air);
    return v;
}
// At fixed F the barrier does not depend on alpha. The irreversible force is
// therefore -K(log J + alpha); the Cauchy cap is multiplied by J. Projection
// of its exact backward-Euler root onto [alpha_old,alpha_limit] is the KKT update.
inline double return_volume(double J,double K,double cap,double H,double limit,double logJ,double& alpha){
    const double ev=logJ+alpha;
    const double f=-K*ev-J*(cap+H*alpha);
    if(f<=0. || alpha>=limit)return 0.;
    const double da=std::min(f/(K+J*H),limit-alpha);
    alpha+=da;
    return -K*da*(ev+.5*da);
}
}
