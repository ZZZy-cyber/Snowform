// Contact geometry follows the frozen parcel SAT and material lip trace in sf28_push.
struct PairRow {int n,id[54];double a[54],inv,gap,jn;V nrm,jt;};
__device__ void trace_pair(PairRow&r,int p,V xp,V off,double sign,GridSpec g,const int*slots){
    Shape sh(xp,g);
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        double w=sh.value(a,b,c);if(w<=1e-25)continue;
        int k=slots[27LL*p+9*a+3*b+c],q=0;
        while(q<r.n&&r.id[q]!=k)q++;
        if(q==r.n){r.n++;r.id[q]=k;r.a[q]=0;}
        r.a[q]+=sign*(w+dot(sh.grad(a,b,c,g.h),off));
    }
}
__device__ V lip_normal(const double*F,V n){return (cross(col(F,1),col(F,2))*n.x+cross(col(F,2),col(F,0))*n.y+cross(col(F,0),col(F,1))*n.z)*(1/det(F));}
__global__ void pair_rows_kernel(int n,GridSpec g,const int*pairs,const int*type,const double*Q,const double*N,
      const double*X,const double*x,const double*F,const double*half,const double*volume,const int*slots,
      const double*grid,PairRow*rows){
    int s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=n)return;
    PairRow&r=rows[s];r.n=0;r.inv=0;r.jn=0;r.jt={};
    int a=pairs[2*s],b=pairs[2*s+1];V xa=rd(x+3*a),xb=rd(x+3*b),common;
    if(type[s]==0){
        V q=rd(Q+3*s),n0=rd(N+3*s),fa=xa+mv(F+9*a,q-rd(X+3*a)),fb=xb+mv(F+9*b,q-rd(X+3*b));
        V normal=lip_normal(F+9*a,n0)+lip_normal(F+9*b,n0);double nn=norm(normal);if(nn<1e-10)return;
        r.nrm=normal*(1/nn);V diff=fb-fa;r.gap=dot(diff,r.nrm);
        if(norm(diff-r.nrm*r.gap)>1.8*cbrt(fmax(volume[a],volume[b]))||r.gap>.15*g.h)return;
        common=(fa+fb)*.5;
    }else{
        V ab=xb-xa,A[3],B[3];double radius=0;
        for(int k=0;k<3;k++){A[k]=col(F+9*a,k)*half[3*a+k];B[k]=col(F+9*b,k)*half[3*b+k];radius+=norm(A[k])+norm(B[k]);}
        if(norm(ab)>radius+.15*g.h)return;
        double gap=-INFINITY;V axis{};
        auto sat=[&](V u){double l=norm(u);if(l<1e-16)return;u=u*(1/l);if(dot(ab,u)<0)u=u*(-1);
            double h=dot(ab,u);for(int k=0;k<3;k++)h-=fabs(dot(A[k],u))+fabs(dot(B[k],u));if(h>gap){gap=h;axis=u;}};
        for(int k=0;k<3;k++){sat(cross(A[(k+1)%3],A[(k+2)%3]));sat(cross(B[(k+1)%3],B[(k+2)%3]));}
        for(int k=0;k<3;k++)for(int j=0;j<3;j++)sat(cross(A[k],B[j]));
        if(gap>.15*g.h)return;
        for(int k=0;k<6;k++){V u=cross(axis,k<3?A[k]:B[k-3]);double l=norm(u);if(l<1e-15)continue;u=u*(1/l);
            double width=-fabs(dot(ab,u));for(int j=0;j<3;j++)width+=fabs(dot(A[j],u))+fabs(dot(B[j],u));
            if(width<=1e-9*g.h)return;}
        V fa=xa,fb=xb;
        for(int k=0;k<3;k++){
            double u=dot(A[k],axis),v=dot(B[k],axis);
            if(fabs(u)>1e-11*norm(A[k]))fa+=A[k]*(u>0?1:-1);
            if(fabs(v)>1e-11*norm(B[k]))fb+=B[k]*(v>0?-1:1);
        }
        common=(fa+fb)*.5;r.gap=gap;r.nrm=axis;
    }
    trace_pair(r,a,xa,common-xa,-1,g,slots);trace_pair(r,b,xb,common-xb,1,g,slots);
    for(int k=0;k<r.n;k++)r.inv+=r.a[k]*r.a[k]/grid[10LL*r.id[k]];
}
__global__ void pair_project_kernel(int n,PairRow*r,const int*order,double*grid,double dt,double mu,double*work){
    int s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=n)return;auto& c=r[order[s]];
    if(c.inv<=1e-12)return;V v{};for(int k=0;k<c.n;k++)v+=rd(grid+10LL*c.id[k]+1)*c.a[k];
    double vn=dot(v,c.nrm),jn=fmax(0.,c.jn+(-fmax(0.,c.gap)/dt-vn)/c.inv);
    V jt=c.jt-(v-c.nrm*vn)*(1/c.inv);double cap=mu*jn,l=norm(jt);if(l>cap)jt=jt*(cap/l);
    V J=c.nrm*(jn-c.jn)+jt-c.jt;c.jn=jn;c.jt=jt;
    atomicAdd(work,dot(v,J)+.5*c.inv*dot(J,J));
    for(int k=0;k<c.n;k++){double*p=grid+10LL*c.id[k];wr(p+1,rd(p+1)+J*(c.a[k]/p[0]));}
}
__global__ void pair_read_kernel(int n,const PairRow*r,double*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){
        out[4*i]=r[i].inv;out[4*i+1]=r[i].inv>0?r[i].gap:0;out[4*i+2]=r[i].jn;out[4*i+3]=norm(r[i].jt);}
}
extern "C" int pairrow_size(){return sizeof(PairRow);}
extern "C" int pair_rows_gpu(int n,GridSpec g,const int*ab,const int*type,const double*q,const double*normal,
        const double*X,const double*x,const double*f,const double*half,const double*vol,const int*slots,const double*grid,PairRow*r){
    LAUNCH(n,pair_rows_kernel,g,ab,type,q,normal,X,x,f,half,vol,slots,grid,r);
}
extern "C" int pair_project_gpu(int n,PairRow*r,const int*order,double*grid,double dt,double mu,double*work){
    LAUNCH(n,pair_project_kernel,r,order,grid,dt,mu,work);
}
extern "C" int pair_read_gpu(int n,const PairRow*r,double*out){LAUNCH(n,pair_read_kernel,r,out);}

