// Orthographic shadow depth along the source direction, SI meters.
// Rasterize two-sided surfaces using exact barycentric depth per ray.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void depth_map(const double* pts, const int32_t* faces, int nf,
                          double pitch, double u0, double v0, int nu, int nv,
                          double* depth) {
    for (int i = 0; i < nf; ++i) {
        const double* a = pts + 3 * faces[3*i];
        const double* b = pts + 3 * faces[3*i+1];
        const double* c = pts + 3 * faces[3*i+2];
        double ub=b[0]-a[0], vb=b[1]-a[1], uc=c[0]-a[0], vc=c[1]-a[1];
        double det=ub*vc-uc*vb;
        if (std::abs(det) < 1e-22) continue;
        int x0=std::max(0,int(std::ceil((std::min({a[0],b[0],c[0]})-u0)/pitch)));
        int x1=std::min(nu-1,int(std::floor((std::max({a[0],b[0],c[0]})-u0)/pitch)));
        int y0=std::max(0,int(std::ceil((std::min({a[1],b[1],c[1]})-v0)/pitch)));
        int y1=std::min(nv-1,int(std::floor((std::max({a[1],b[1],c[1]})-v0)/pitch)));
        for (int y=y0;y<=y1;y++) for (int x=x0;x<=x1;x++) {
            double du=u0+x*pitch-a[0], dv=v0+y*pitch-a[1];
            double l=(du*vc-dv*uc)/det, m=(ub*dv-vb*du)/det;
            if (l>=-1e-9 && m>=-1e-9 && l+m<=1.000000001) {
                double z=a[2]+l*(b[2]-a[2])+m*(c[2]-a[2]);
                depth[y*nu+x]=std::max(depth[y*nu+x],z);
            }
        }
    }
}

#include <vector>
// Finite-volume thin-slab Poisson equation. Jacobi-preconditioned CG with
// SI conductances. Dead vertices and their incidents are excluded.
extern "C" int front_flux(int n,int ne,const int32_t* ei,const int32_t* ej,
     const double* edge_shape,const double* h,const double* surface,
     const double* power,double k,double vertical_factor,double* front,
     double* theta,double* max_superheat) {
    std::vector<double> B(n),D(n),G(ne),r(n),z(n),p(n),ap(n);
    double norm=0.,rho=0.;
    for(int i=0;i<n;i++) {
        B[i]=h[i]>0?vertical_factor*k*surface[i]/h[i]:0.;
        D[i]=B[i];
    }
    for(int e=0;e<ne;e++) {
        int i=ei[e],j=ej[e];
        G[e]=h[i]>0 && h[j]>0?k*edge_shape[e]*(h[i]+h[j])*.5:0.;
        D[i]+=G[e]; D[j]+=G[e];
    }
    auto multiply=[&](const double* x,std::vector<double>& y) {
        for(int i=0;i<n;i++) y[i]=B[i]*x[i];
        for(int e=0;e<ne;e++) {
            int i=ei[e],j=ej[e]; double f=G[e]*(x[i]-x[j]);
            y[i]+=f; y[j]-=f;
        }
    };
    for(int i=0;i<n;i++) if(!B[i]) theta[i]=0.;
    multiply(theta,ap);
    for(int i=0;i<n;i++) {
        r[i]=power[i]-ap[i];
        z[i]=D[i]>0?r[i]/D[i]:0.;
        p[i]=z[i]; rho+=r[i]*z[i];
        if(D[i]>0) norm+=power[i]*power[i]/D[i];
    }
    int it=0;
    while(rho>std::max(1e-65,1e-20*norm) && it++<900) {
        multiply(p.data(),ap);
        double denom=0.;
        for(int i=0;i<n;i++) denom+=p[i]*ap[i];
        if(denom<=0) return -2;
        double alpha=rho/denom, next=0.;
        for(int i=0;i<n;i++) {
            theta[i]+=alpha*p[i]; r[i]-=alpha*ap[i];
            z[i]=D[i]>0?r[i]/D[i]:0.;
            next+=r[i]*z[i];
        }
        double beta=next/rho; rho=next;
        for(int i=0;i<n;i++) p[i]=z[i]+beta*p[i];
    }
    *max_superheat=0.;
    for(int i=0;i<n;i++) {
        front[i]=std::max(theta[i],0.)*B[i];
        *max_superheat=std::max(*max_superheat,theta[i]);
    }
    return it;
}

// Local enthalpy limiter on the original connected triangle edges. During an
// explicit step a front can exhaust its column: return the unresolved flux
// across those available ice neighbors which still have capacity.
extern "C" void route_heat(int n,int ne,const int32_t* ei,const int32_t* ej,
     const double* shape,const double* h,double* capacity,double* excess,double* used) {
    std::vector<double> denom(n),flows(n);
    for(int pass=0;pass<5;pass++) {
        std::fill(denom.begin(),denom.end(),0.);
        std::fill(flows.begin(),flows.end(),0.);
        for(int e=0;e<ne;e++) {
            int i=ei[e],j=ej[e];
            if(!h[i] || !h[j]) continue;
            double g=shape[e]*(h[i]+h[j]);
            if(excess[i]>0 && capacity[j]>0) denom[i]+=g;
            if(excess[j]>0 && capacity[i]>0) denom[j]+=g;
        }
        for(int e=0;e<ne;e++) {
            int i=ei[e],j=ej[e];
            if(!h[i] || !h[j]) continue;
            double g=shape[e]*(h[i]+h[j]);
            if(denom[i] && capacity[j]>0) flows[j]+=excess[i]*g/denom[i];
            if(denom[j] && capacity[i]>0) flows[i]+=excess[j]*g/denom[j];
        }
        double routed=0.;
        for(int i=0;i<n;i++) {
            if(denom[i]>0) excess[i]=0.;
            double q=std::min(flows[i],capacity[i]);
            used[i]+=q; capacity[i]-=q; excess[i]+=flows[i]-q; routed+=q;
        }
        if(routed<1e-20) break;
    }
}
