#pragma once
#include <algorithm>
#include <cmath>
#include "slope_q25_shear.hpp"
#include "slope_q26_volume.hpp"

namespace snow27 {
struct Response {
    double tau[3];   // In-plane Kirchhoff stress xx,xz,zz (Pa).
    double energy;   // Recoverable energy per original volume (J/m3).
    double pressure; // Mean in-plane Cauchy compression (Pa).
    double J;
};
inline bool material(const double* F,double rho0,double E,double nu,
                     double cohesion,double mu,double cap,double H,
                     double* history,Response& r,bool commit=true) {
    // History: log pore collapse, inverse right plastic metric xx,xz,zz,
    // accumulated plastic shear, shear dissipation and pore dissipation (J/m3).
    constexpr double lock_density=585., ice_density=917.;
    if (!(rho0>0 && rho0<lock_density && E>0 && nu>-.99 && nu<.5 &&
          cohesion>=0 && mu>=0 && cap>=0 && H>=0)) return false;
    const double J=F[0]*F[3]-F[1]*F[2];
    const double norm2=F[0]*F[0]+F[1]*F[1]+F[2]*F[2]+F[3]*F[3];
    const double ice=rho0/ice_density, lock=rho0/lock_density;
    if (!(snow25::admissible(J,norm2) && J>ice)) return false;
    const double shear=E/(2*(1+nu));
    const double K=shear+E*nu/((1+nu)*(1-2*nu));
    const double gap=lock-ice;
    const snow26::Site site{rho0,ice,lock,std::log(lock_density/rho0),
                           1./gap,(gap/lock)*(gap/lock)};
    double alpha=history[0];
    if (!(alpha>=0 && alpha<=site.alpha_limit)) return false;
    const double logJ=std::log(J);
    const double crush=commit ? snow26::return_volume(J,K,cap,H,site.alpha_limit,logJ,alpha) : 0.;
    const auto vol=snow26::evaluate(J,alpha,K,site,logJ);
    snow25::History plastic{history[1],history[2],history[3],history[4],history[5],cohesion,mu};
    const auto dev=snow25::deviator(F[0],F[1],F[2],F[3],J,shear,vol.tau,plastic,
                                   commit,std::exp(2.4*alpha));
    r={{vol.tau+dev.xx,dev.xz,vol.tau+dev.zz},vol.energy+dev.energy,-vol.tau/J,J};
    if (!(std::isfinite(r.energy)&&std::isfinite(r.tau[0])&&std::isfinite(r.tau[1])&&std::isfinite(r.tau[2]))) return false;
    if (commit) {
        history[0]=alpha; history[1]=plastic.xx; history[2]=plastic.xz; history[3]=plastic.zz;
        history[4]=plastic.gamma; history[5]=plastic.diss; history[6]+=crush;
    }
    return true;
}
}

