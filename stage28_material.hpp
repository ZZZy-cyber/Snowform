#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include "slope_q26_volume.hpp"

namespace snow28 {
// All stresses and energies are Kirchhoff or per unit reference volume, respectively.
using Matrix = std::array<double,9>;
inline Matrix product(const Matrix& a,const Matrix& b) {
    Matrix out{};
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k)
        out[3*i+j]+=a[3*i+k]*b[3*k+j];
    return out;
}
inline Matrix transpose(const Matrix& a) {return {a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]};}
inline Matrix adjugate(const Matrix& a) {
    return {a[4]*a[8]-a[5]*a[7],a[2]*a[7]-a[1]*a[8],a[1]*a[5]-a[2]*a[4],
            a[5]*a[6]-a[3]*a[8],a[0]*a[8]-a[2]*a[6],a[2]*a[3]-a[0]*a[5],
            a[3]*a[7]-a[4]*a[6],a[1]*a[6]-a[0]*a[7],a[0]*a[4]-a[1]*a[3]};
}
// Symmetric Jacobi, eigenvectors are columns. Degenerate eigenspaces have no
// unique normal; fracture code must use the positive driving threshold.
inline void principal(Matrix a,Matrix& axes,std::array<double,3>& lambda) {
    axes={1,0,0,0,1,0,0,0,1};
    for(int sweep=0;sweep<9;++sweep){
        bool active=false;
        for(int i=0;i<2;++i)for(int j=i+1;j<3;++j){
            double off=a[3*i+j];
            if(std::abs(off)<=1e-15*(std::abs(a[3*i+i])+std::abs(a[3*j+j]))) continue;
            active=true;
            double h=(a[3*j+j]-a[3*i+i])/(2*off);
            double t=std::copysign(1.,h)/(std::abs(h)+std::hypot(1.,h));
            double c=1/std::sqrt(1+t*t),s=t*c;
            a[3*i+i]-=t*off;a[3*j+j]+=t*off;
            a[3*i+j]=a[3*j+i]=0;
            for(int k=0;k<3;++k){
                if(k!=i && k!=j){
                    double u=a[3*k+i],v=a[3*k+j];
                    a[3*k+i]=a[3*i+k]=c*u-s*v;
                    a[3*k+j]=a[3*j+k]=s*u+c*v;
                }
                double u=axes[3*k+i],v=axes[3*k+j];
                axes[3*k+i]=c*u-s*v;axes[3*k+j]=s*u+c*v;
            }
        }
        if(!active)break;
    }
    lambda={a[0],a[4],a[8]};
}
inline Matrix reconstruct(const Matrix& n,const std::array<double,3>& d) {
    Matrix u=n;
    for(int i=0;i<9;++i)u[i]*=d[i%3];
    return product(u,transpose(n));
}

// Public response layout: tau[0:9], tau_plus[9:18], undamaged tau[18:27],
// tensile norm[27], normal[28:31], elastic[31], psi_plus[32], J[33], psi0[34].
inline bool trial(const double* fp,const double* m,double* hist,double* out){
    Matrix F,A;std::copy_n(fp,9,F.begin());std::copy_n(hist,9,A.begin());
    Matrix inv=adjugate(F);
    const double J=F[0]*inv[0]+F[1]*inv[3]+F[2]*inv[6];
    const double solid=m[0]/917.,lock=m[0]/585.;
    if(!(J>solid) || !std::isfinite(J)) return false;
    const double L=std::log(J),K=m[1]/(3*(1-2*m[2])),G=m[1]/(2*(1+m[2]));
    snow26::Site site{m[0],solid,lock,std::log(585./m[0]),1./(lock-solid),std::pow((lock-solid)/lock,2)};
    Matrix axes;
    std::array<double,3> lambda,le;
    principal(product(product(F,A),transpose(F)),axes,lambda);
    if(!(lambda[0]>0 && lambda[1]>0 && lambda[2]>0))return false;
    for(int i=0;i<3;++i)le[i]=.5*std::log(lambda[i])-L/3.;
    double q2=0;for(double e:le)q2+=e*e;
    const double d=hist[14];
    const double alpha_old=hist[9];
    snow26::return_volume(J,K,m[10],m[11],site.alpha_limit,L,hist[9]);
    if(hist[9]>alpha_old){
        // Physical pore dissipation is integral of the active yield pressure
        // along the irreversible path. A fixed-F return would also charge the
        // artificial elastic trial overshoot. Compute J(alpha_mid) on the cap.
        const double midpoint=.5*(hist[9]+alpha_old), cap=m[10]+m[11]*midpoint;
        double logJflow=-midpoint;
        for(int i=0;i<3;++i){
            const double a=std::exp(logJflow)*cap/K;
            logJflow-=(logJflow+midpoint+a)/(1.+a);
        }
        hist[11]+=(hist[9]-alpha_old)*std::exp(logJflow)*cap;
    }
    const auto vol=snow26::evaluate(J,hist[9],K,site,L);
    const double tensileVol=K*std::max(0.,L+hist[9]);
    const double q=(1.-d)*2*G*std::sqrt(.5*q2);
    const double p=std::max(0.,-vol.tau);
    const double limit=J*m[8]*std::exp(2.4*hist[9])+m[9]*p;
    if(q>limit){
        const double scale=limit/q;
        const double dgamma=(1-scale)*std::sqrt(2*q2);
        hist[10]+=dgamma;
        hist[12]+=limit*dgamma; // Actual returned shear traction is conjugate to gamma.
        std::array<double,3> isochoric;
        for(int i=0;i<3;++i){
            le[i]*=scale;isochoric[i]=std::exp(2*(le[i]+L/3.));
        }
        for(double& v:inv)v/=J;
        A=product(product(inv,reconstruct(axes,isochoric)),transpose(inv));
        std::copy_n(A.begin(),9,hist);
        q2*=scale*scale;
    }
    std::array<double,3> dev;
    double pos=0;int imax=0;
    for(int i=0;i<3;++i){
        dev[i]=2*G*le[i];
        pos+=std::pow(std::max(0.,dev[i]+vol.tau),2);
        if(dev[i]>dev[imax])imax=i;
    }
    const auto shear=reconstruct(axes,dev);
    for(int k=0;k<9;++k){
        bool diag=k%4==0;
        out[18+k]=shear[k]+(diag?vol.tau:0.);
        out[9+k]=shear[k]+(diag?tensileVol:0.);
        out[k]=out[18+k]-d*out[9+k];
    }
    out[27]=std::sqrt(pos)/m[1];
    for(int k=0;k<3;++k)out[28+k]=axes[k*3+imax];
    out[34]=vol.energy+G*q2;out[32]=.5*tensileVol*tensileVol/K+G*q2;
    out[31]=out[34]-d*out[32];out[33]=J;
    return std::isfinite(out[27]) && std::isfinite(out[31]);
}
inline bool damage(double eq,const double* m,double* hist,double* out,double tail){
    if(!std::isfinite(eq) || eq<0)return false;
    hist[13]=std::max(hist[13],eq);
    // Negative e0 is the explicit "weak-layer mode-I unavailable" sentinel.
    if(m[6]<0 || hist[13]<=m[6])return true;
    const double traction=std::exp(-(hist[13]-m[6])/(m[7]-m[6]));
    const double d=std::max(hist[14],traction<=tail?1.:1.-m[6]/hist[13]*traction);
    hist[15]+=(d-hist[14])*out[32];hist[14]=d;
    for(int k=0;k<9;++k)out[k]=out[18+k]-d*out[9+k];
    out[31]=out[34]-d*out[32];
    return true;
}
}
