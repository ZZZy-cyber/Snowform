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

using Vec = std::array<double,3>;
inline double sum(const Vec& x){return x[0]+x[1]+x[2];}
// Complementary Hencky elasticity plus unilateral tensile compliance.
// In principal axes E*e_i=(1+nu)*t_i-nu*sum(t)+(1/g-1)*max(t_i,0).
// The active set is contiguous in sorted principal stretch order.
struct Split { Vec intact,plus,stress; double u,drive,mean,q; };
inline Split split(const Vec& dev,double ev,double G,double lam,double loss){
    const double nu=lam/(2*(lam+G)), E=2*G*(1+nu),g=1-loss;
    Vec strain{},sorted{};Split s{};
    for(int i=0;i<3;++i)strain[i]=dev[i]+ev/3;
    sorted=strain;std::sort(sorted.begin(),sorted.end());
    const double neg=1/(1+nu),pos=g/(1+nu*g);
    double scaled_sum=0;
    for(int k=0;k<=3;k++){
        double rhs=0;
        for(int i=0;i<3;i++)rhs+=sorted[i]*(i<k?neg:pos);
        scaled_sum=rhs/(1-nu*(k*neg+(3-k)*pos));
        if(k==3 || sorted[k]+nu*scaled_sum>=0)break;
    }
    for(int i=0;i<3;i++){
        double y=strain[i]+nu*scaled_sum;
        // eff stays defined for g=0; the macroscopic tensile stress is zero.
        s.plus[i]=E*std::max(0.,y)/(1+nu*g);
        s.stress[i]=g*s.plus[i]+E*neg*std::min(0.,y);
        s.intact[i]=2*G*dev[i]+(lam+2*G/3)*ev;
        s.u+=.5*s.stress[i]*strain[i];
        s.drive+=.5*s.plus[i]*s.plus[i]/E;
    }
    s.mean=sum(s.stress)/3;for(double v:s.stress)s.q+=.5*(v-s.mean)*(v-s.mean);
    s.q=std::sqrt(s.q);return s;
}

inline bool trial(const double* fp,const double* m,double* h,double* out){
    Matrix F,A,axes;std::copy_n(fp,9,F.begin()); std::copy_n(h,9,A.begin());
    Matrix inv=adjugate(F);const double J=F[0]*inv[0]+F[1]*inv[3]+F[2]*inv[6];
    const double solid=m[0]/917.,lock=m[0]/585.;
    if(!(J>solid) || !std::isfinite(J))return false;
    const double L=std::log(J),K=m[1]/(3*(1-2*m[2])),G=m[1]/(2*(1+m[2])),lam=K-2*G/3;
    snow26::Site site{m[0],solid,lock,std::log(585./m[0]),1./(lock-solid),std::pow((lock-solid)/lock,2)};
    // Setting ev=0 here isolates the pore-wall barrier from skeleton elasticity.
    const auto barrier=snow26::evaluate(J,-L,K,site,L);
    Vec eigen,dev;principal(product(product(F,A),transpose(F)),axes,eigen);
    for(int i=0;i<3;i++){
        if(!(eigen[i]>0))return false;
        dev[i]=.5*std::log(eigen[i]);
    }
    const double mean=sum(dev)/3;
    for(double& v:dev)v-=mean;
    const double g=(1-h[14])*(1-h[14]);
    const double d=1-g;bool sheared=false;
    auto response=[&](){return split(dev,L+h[9],G,lam,d);};
    auto cohesion=[&](double p){return J*m[8]*std::exp(2.4*h[9])+m[9]*std::max(0.,-p-barrier.tau);};
    Split s=response();
    // Alternating scalar returns maintain both constraints for mixed loading.
    // Within each plastic subincrement, stress and flow remain coaxial.
    for(int coupling=0;coupling<24;coupling++){
        bool changed=false;
        if(-s.mean>J*(m[10]+m[11]*h[9])+1e-6 && h[9]<site.alpha_limit){
            const double old=h[9];double lo=old,hi=site.alpha_limit;
            if(d==0 || (dev[0]==0 && dev[1]==0 && dev[2]==0)){snow26::return_volume(J,K,m[10],m[11],site.alpha_limit,L,h[9]);}
            else{
                for(int i=0;i<34;i++){
                    double mid=.5*(lo+hi);auto v=split(dev,L+mid,G,lam,d);
                    if(-v.mean>J*(m[10]+m[11]*mid))lo=mid;else hi=mid;
                }
                h[9]=hi;
            }
            s=response(); h[11]+=std::max(0.,-s.mean)*(h[9]-old);changed=true;
        }
        if(s.q>cohesion(s.mean)+1e-6){
            Vec start=dev;double lo=0,hi=1;
            if(d==0)lo=cohesion(s.mean)/s.q;
            else for(int i=0;i<34;i++){
                double mid=.5*(lo+hi);for(int j=0;j<3;j++)dev[j]=mid*start[j];
                Split state=response();if(state.q>cohesion(state.mean))hi=mid;else lo=mid;
            }
            for(int i=0;i<3;i++)dev[i]=lo*start[i];s=response();
            double magnitude=0,work=0;
            for(int i=0;i<3;i++){double ep=start[i]-dev[i];magnitude+=ep*ep;work+=(s.stress[i]-s.mean)*ep;}
            if(work < -1e-8)return false;
            h[10]+=std::sqrt(2*magnitude);h[12]+=std::max(0.,work);sheared=true;changed=true;
        }
        if(!changed)break;
        if(coupling==23)return false;
    }
    if(sheared){
        Vec zz;for(int i=0;i<3;i++)zz[i]=std::exp(2*(dev[i]+L/3));
        for(double& v:inv)v/=J;
        A=product(product(inv,reconstruct(axes,zz)),transpose(inv));std::copy(A.begin(),A.end(),h);
    }
    Vec total=s.intact,actual=s.stress;
    for(int i=0;i<3;i++){total[i]+=barrier.tau;actual[i]+=barrier.tau;}
    Matrix undamaged=reconstruct(axes,total),tension=reconstruct(axes,s.plus),stress=reconstruct(axes,actual);
    for(int i=0;i<9;i++){out[i]=stress[i];out[9+i]=tension[i];out[18+i]=undamaged[i];out[35+i]=axes[i];}
    int imax=int(std::max_element(s.plus.begin(),s.plus.end())-s.plus.begin());
    double p2=0;for(double x:s.plus)p2+=x*x;
    out[27]=std::sqrt(p2)/m[1];
    for(int i=0;i<3;i++){out[28+i]=axes[3*i+imax];out[44+i]=dev[i];}
    out[47]=L+h[9];out[48]=barrier.tau;out[49]=barrier.energy;
    out[32]=s.drive;out[33]=J;out[34]=.5*K*out[47]*out[47]+G*(dev[0]*dev[0]+dev[1]*dev[1]+dev[2]*dev[2])+barrier.energy;
    out[31]=s.u+barrier.energy;
    return std::isfinite(out[31]) && out[31]>=-1e-8;
}
inline bool damage(double eq,const double* m,double* h,double* out,double){
    if(!(eq>=0.) || !std::isfinite(eq))return false;
    h[13]=std::max(h[13],eq);
    if(m[6]<0)return true;
    // Physical uniaxial chain: e=sigma/E+w/ell; T=ft*(1-w/wc).
    // Replace the exponential branch, never add a separate interface energy.
    const double peak=m[3]/m[1],end=m[4]/(m[3]*m[5]);
    if(!(end>peak))return false;
    if(h[13]<=peak)return true;
    const double ratio=std::max(0.,(end-h[13])/(end-peak));
    const double d=std::max(h[14],1.-std::sqrt(peak*ratio/h[13]));
    if(d<=h[14])return true;
    Vec dev;Matrix axes;std::copy_n(out+44,3,dev.begin());std::copy_n(out+35,9,axes.begin());
    const double G=m[1]/(2*(1+m[2])),lam=m[1]*m[2]/((1+m[2])*(1-2*m[2]));
    auto next=split(dev,out[47],G,lam,1.-(1-d)*(1-d));
    const double stored=next.u+out[49],released=out[31]-stored;
    if(released < -1e-7)return false;
    h[15]+=std::max(0.,released);h[14]=d;
    for(double& v:next.stress)v+=out[48];
    auto actual=reconstruct(axes,next.stress);std::copy(actual.begin(),actual.end(),out);
    out[31]=stored;out[32]=next.drive;return true;
}
}
