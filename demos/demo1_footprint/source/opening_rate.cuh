// After an irreversible cut, an opening jump is a discontinuity in velocity.
// Only remove its traction-free normal part from the skeleton velocity gradient.
// Keep particle translations, rigid spin, compression and tangential modes.
__device__ V cofactor_normal(const double* F,V n){
    return cross(col(F,1),col(F,2))*n.x+cross(col(F,2),col(F,0))*n.y+cross(col(F,0),col(F,1))*n.z;
}
__global__ void select_open_edge(int count,const long long* cut,const int* edges,const long long* ids,
    const double* ref,const double* x,const double* v,const double* F,const double* H,
    const double* begin,const double* normals,unsigned long long* winner,const double* affine=nullptr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    int edge=int(cut[i]),a=edges[2LL*edge],b=edges[2LL*edge+1],pa=ids[a],pb=ids[b];
    V n0=rd(normals+3LL*edge),dX=rd(ref+3LL*b)-rd(ref+3LL*a);
    if(dot(dX,n0)<0)n0=n0*(-1.);
    double refwidth=dot(dX,n0);
    if(refwidth<=1.e-12)return;
    V dx=rd(x+3LL*pb)-rd(x+3LL*pa),dv=rd(v+3LL*pb)-rd(v+3LL*pa);
    for(int side=0;side<2;++side){
        int p=side?pb:pa,local=side?b:a;
        if(H[16LL*p+14]<1.)continue;
        const double *birth=begin+9LL*local;
        V n=cofactor_normal(F+9LL*p,n0);double mag=norm(n);
        if(mag<=1.e-15)continue;n=n*(1/mag);
        double initial=refwidth*det(birth)/fmax(1.e-30,norm(cofactor_normal(birth,n0)));
        double distance=dot(dx,n),opening=distance-initial;
        if(opening<=1.e-12)continue;
        if(affine){
            const double* cp=affine+9LL*p;V spin{};
            for(int k=0;k<3;k++)for(int j=0;j<3;j++)spin[k]+=.5*(cp[3*k+j]-cp[3*j+k])*dx[j];
            if(dot(dv-spin,n)<=0.)continue;
        }
        unsigned long long key=((unsigned long long)__float_as_uint((float)opening)<<32)|(unsigned int)edge;
        atomicMax(winner+p,key);
    }
}
extern "C" int select_open_gpu(int n,const long long* cut,const int* edges,const long long* ids,const double* ref,
    const double* x,const double* v,const double* F,const double* H,const double* begin,const double* normals,
    unsigned long long* winner){
    if(n)select_open_edge<<<(n+127)/128,128>>>(n,cut,edges,ids,ref,x,v,F,H,begin,normals,winner);
    return cudaGetLastError();
}
extern "C" int select_moving_gpu(int n,const long long* cut,const int* edges,const long long* ids,const double* ref,
    const double* x,const double* v,const double* F,const double* H,const double* begin,const double* normals,
    unsigned long long* winner,const double* C){
    if(n)select_open_edge<<<(n+127)/128,128>>>(n,cut,edges,ids,ref,x,v,F,H,begin,normals,winner,C);
    return cudaGetLastError();
}

__device__ void split_open_rate(double* L,double* C,V normal,double rate,const double* state,
                                double* report,double dt,double h,double mass){
    // Project onto stress-null principal directions. Removing this symmetric
    // mode has zero internal stress power. A stressed mode, even in a failed
    // particle under triaxial compression, is left unchanged.
    V n{};double scale=sqrt(frob(state)),tol=1.e-7+1.e-11*scale;
    for(int i=0;i<3;i++){
        V axis=col(state+35,i);
        if(norm(mv(state,axis))<tol)n+=axis*dot(axis,normal);
    }
    double q=norm(n);if(q<=1.e-10)return;
    n=n*(1/q);
    double open=fmin(fmax(0.,dot(n,mv(L,n))),rate*q*q);
    double affine=fmin(fmax(0.,dot(n,mv(C,n))),rate*q*q);
    if(open<=0 && affine<=0)return;
    double kinetic=mass*h*h/8*affine*(2*dot(n,mv(C,n))-affine);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        L[3*i+j]-=open*n[i]*n[j];C[3*i+j]-=affine*n[i]*n[j];
    }
    report[0]+=dt*open;report[1]+=kinetic;
}

__global__ void prepare_open_rate(int count,const unsigned long long* winner,const long long* ids,const int* edges,
    const double* normals,const double* ref,const double* x,const double* v,const double* F,double* samples){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=count)return;
    double* row=samples+9LL*p;row[0]=row[1]=row[2]=0.;
    if(!winner[p])return;
    int e=(unsigned int)winner[p],a=edges[2LL*e],b=edges[2LL*e+1],pa=ids[a],pb=ids[b];
    V n0=rd(normals+3LL*e);
    if(dot(n0,rd(ref+3LL*b)-rd(ref+3LL*a))<0)n0=n0*(-1.);
    V n=cofactor_normal(F+9LL*p,n0);
    wr(row,n*(1/norm(n)));wr(row+3,rd(x+3LL*pb)-rd(x+3LL*pa));wr(row+6,rd(v+3LL*pb)-rd(v+3LL*pa));
}
extern "C" int prepare_open_gpu(int n,const unsigned long long* w,const long long* ids,const int* edges,
    const double* normals,const double* ref,const double* x,const double* v,const double* F,double* samples){
    prepare_open_rate<<<(n+127)/128,128>>>(n,w,ids,edges,normals,ref,x,v,F,samples);return cudaGetLastError();
}
__device__ double opening_speed(const double* L,V n,V dx,V dv){
    V spin{};
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)spin[i]+=.5*(L[3*i+j]-L[3*j+i])*dx[j];
    double span=dot(n,dx);
    return span>0.?fmax(0.,dot(n,dv-spin)/span):0.;
}
__global__ void opening_coupon_kernel(int n,double* L,double* C,const double* geom,const double* state,double* result){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    const double* g=geom+9*p;V nh=rd(g);
    double rate=opening_speed(L+9*p,nh,rd(g+3),rd(g+6));
    split_open_rate(L+9*p,C+9*p,nh,rate,state+50*p,result+2*p,.001,.002,1.);
}
extern "C" int opening_coupon_gpu(int n,double* l,double* c,const double* g,const double* s,double* out){
    opening_coupon_kernel<<<(n+63)/64,64>>>(n,l,c,g,s,out);return cudaGetLastError();
}

