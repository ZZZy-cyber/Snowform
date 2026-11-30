// Volume-conserving descent of the true triangle free area, exposed rim area and gravity.
// Local coordinates and heights in micrometres. Each accepted transfer follows one wet edge.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" int relax_sheet(int n,int nf,int ne,const double* xy,const double* z,const double* area,
    const int32_t* f,const int32_t* ei,const int32_t* ej,const double* rim,const uint8_t* movable,
    const double* h0,double* h,double* pool,int iterations,double ell,double grav,double* result) {
    std::vector<double> gr(n),diag(n),change(n),mix(n),flow(ne),out(n),ratio(n),hnext(n),pnext(n);
    std::vector<int> deg(n,0);
    for(int k=0;k<ne;k++){deg[ei[k]]++;deg[ej[k]]++;}
    auto eval=[&](const double* hh,bool gradient,double& physical){
        if(gradient){std::fill(gr.begin(),gr.end(),0.);std::fill(diag.begin(),diag.end(),0.);}
        double energy=0.,prox=0.;
        for(int k=0;k<nf;k++) {
            const int a=f[3*k],b=f[3*k+1],c=f[3*k+2];
            const double dx1=xy[2*b]-xy[2*a],dy1=xy[2*b+1]-xy[2*a+1],dx2=xy[2*c]-xy[2*a],dy2=xy[2*c+1]-xy[2*a+1];
            const double ua=z[a]+hh[a],ub=z[b]+hh[b],uc=z[c]+hh[c];
            const double dz1=ub-ua,dz2=uc-ua,nx=dy1*dz2-dz1*dy2,ny=dz1*dx2-dx1*dz2,nz=dx1*dy2-dy1*dx2;
            const double mag=std::sqrt(nx*nx+ny*ny+nz*nz);
            if(mag<=0.)continue;
            const double wa=.5*std::abs(nz),sum=ua+ub+uc;
            energy+=.5*mag+grav*(wa/24.)*(sum*sum+ua*ua+ub*ub+uc*uc);
            if(!gradient)continue;
            const double gx[3]={dy2-dy1,-dy2,dy1},gy[3]={dx1-dx2,dx2,-dx1},u[3]={ua,ub,uc};
            const int ids[3]={a,b,c};
            for(int j=0;j<3;j++){
                int id=ids[j];
                gr[id]+=.5*(gx[j]*nx+gy[j]*ny)/mag+grav*(wa/12.)*(sum+u[j]);
                // Positive curvature bound of the convex triangle area.
                diag[id]+=.5*(gx[j]*gx[j]+gy[j]*gy[j])/mag+std::abs(grav)*wa/6.;
            }
        }
        for(int i=0;i<n;i++) {
            const double d=hh[i]-h0[i];
            energy+=rim[i]*hh[i];
            prox+=.5*area[i]*d*d/(ell*ell);
            if(gradient){
                gr[i]=area[i]>0?(gr[i]+rim[i])/area[i]+d/(ell*ell):0.;
                diag[i]=(diag[i]+area[i]/(ell*ell))/std::max(1e-60,area[i]*area[i]);
            }
        }
        physical=energy;return energy+prox;
    };
    double phys0,phys,old=eval(h,false,phys0);phys=phys0;
    double moved=0.;int steps=0;
    for(int it=0;it<iterations;it++){
        eval(h,true,phys);
        std::fill(out.begin(),out.end(),0.);
        for(int k=0;k<ne;k++){
            const int i=ei[k],j=ej[k];
            const double denom=(diag[i]+diag[j])*std::max(deg[i],deg[j]);
            double v=denom>0?2.5*(gr[i]-gr[j])/denom:0.;
            if(v>0)out[i]+=v;else out[j]-=v;
            flow[k]=v;
        }
        for(int i=0;i<n;i++){
            const double floor=std::min(h0[i],1.e-6);
            ratio[i]=out[i]>0?std::min(1.,std::max(0.,(h[i]-floor)*area[i])/out[i]):1.;
        }
        std::fill(change.begin(),change.end(),0.);std::fill(mix.begin(),mix.end(),0.);
        double moved_step=0.;
        for(int k=0;k<ne;k++){
            int a=ei[k],b=ej[k];double v=flow[k];if(v<0){std::swap(a,b);v=-v;}
            v*=ratio[a];double share=h[a]>0?std::min(1.,std::max(0.,pool[a]/h[a])):0.;
            change[a]-=v;change[b]+=v;mix[a]-=v*share;mix[b]+=v*share;moved_step+=v;
        }
        double fraction=1.,next=old,pnew=phys;
        bool accepted=false;
        for(int bt=0;bt<14;bt++,fraction*=.5){
            for(int i=0;i<n;i++){
                hnext[i]=movable[i]?h[i]+fraction*change[i]/area[i]:h[i];
                pnext[i]=movable[i]?pool[i]+fraction*mix[i]/area[i]:pool[i];
            }
            next=eval(hnext.data(),false,pnew);
            if(next<=old+1e-12 && pnew<=phys0+1e-12){accepted=true;break;}
        }
        if(!accepted)break;
        std::copy(hnext.begin(),hnext.end(),h);std::copy(pnext.begin(),pnext.end(),pool);
        moved+=fraction*moved_step;steps++;
        if(std::abs(next-old)<1.e-12*std::max(1.,std::abs(old))) {old=next;phys=pnew;break;}
        old=next;phys=pnew;
    }
    result[0]=phys0;result[1]=phys;result[2]=moved;return steps;
}
