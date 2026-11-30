// Each row owns its coefficients and accumulates both orientations of each face.
__device__ double grad(const double* f,int i,int n,int s){
    int x=i/(n*n),y=i/n%n,z=i%n;
    if(x==0||x+1==n||y==0||y+1==n||z==0||z+1==n)return 0.;
    return .5*(f[i+s]-f[i-s]);
}
__device__ double area_face(const double* f,int a,int b,int n,int axis,double dx){
    int strides[3]={n*n,n,1};double mag=0.,ax=0.;
    for(int d=0;d<3;d++){
        double c=grad(f,a,n,strides[d])+grad(f,b,n,strides[d]);
        mag+=c*c;if(d==axis)ax=fabs(c);
    }
    return dx*dx*fabs(f[a]-f[b])*(mag>1e-16?ax/sqrt(mag):1.);
}
extern "C" __global__ void assemble(int n,double dx,double h,double bath,const double* f,
    const double* temp,const double* wet,double* k,double* diag,double* rhs,unsigned char* active){
    int i=blockIdx.x*blockDim.x+threadIdx.x,N=n*n*n;if(i>=N)return;
    double screen=.6*dx*dx*dx*(h/.6)*(h/.6)*(1-f[i])*wet[i],D=screen,R=screen*bath;
    active[i]=screen>1e-16;
    int strides[3]={n*n,n,1};
    for(int axis=0;axis<3;axis++){
        int s=strides[axis],pos=(i/s)%n;
        if(!pos||pos+1==n){double g=1.2*dx*wet[i]*(1-f[i]);D+=g;R+=g*bath;}
        k[axis*N+i]=0;
        for(int sign=-1;sign<=1;sign+=2){
            if((sign<0&&!pos)||(sign>0&&pos+1==n))continue;
            int j=i+sign*s;
            double g=.6*dx*(1-fmax(f[i],f[j]))*fmin(wet[i],wet[j]);
            if(g>1e-16){D+=g;if(sign>0)k[axis*N+i]=g;}
            if(f[j]-f[i]<1e-10)continue;
            g=1.2*area_face(f,i,j,n,axis,dx)*wet[i]/dx;D+=g;R+=g*temp[j];
        }
    }
    diag[i]=D;rhs[i]=R;
}
extern "C" __global__ void product(int n,const double* k,const double* diag,const unsigned char* active,const double* x,double* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x,N=n*n*n;if(i>=N)return;
    if(!active[i]){out[i]=0.;return;}
    int strides[3]={n*n,n,1};double y=diag[i]*x[i];
    for(int d=0;d<3;d++){
        int s=strides[d],pos=i/s%n;
        if(pos)y-=k[d*N+i-s]*x[i-s];
        if(pos+1<n)y-=k[d*N+i]*x[i+s];
    }
    out[i]=y;
}
extern "C" __global__ void external(int n,double dx,const double* f,const double* temp,
    const double* wet,const double* ext,double* env,double* sums){
    int i=blockIdx.x*blockDim.x+threadIdx.x,N=n*n*n;if(i>=N)return;
    double wq=0.,aq=0.,wa=0.,da=0.;int strides[3]={n*n,n,1};
    if(f[i]>0)for(int axis=0;axis<3;axis++){
        int s=strides[axis],pos=i/s%n;
        for(int sign=-1;sign<=1;sign+=2){
            if((sign<0&&!pos)||(sign>0&&pos+1==n))continue;
            int j=i+sign*s;if(f[i]-f[j]<1e-10)continue;
            double area=area_face(f,i,j,n,axis,dx),w=wet[j],T=temp[i]+273.15;
            double hr=.97*5.670374419e-8*(295.15+T)*(295.15*295.15+T*T);
            wa+=area*w;da+=area*(1-w);
            wq+=1.2*area*w/dx*(ext[j]-temp[i]);aq+=(7+hr)*area*(1-w)*(22-temp[i]);
        }
    }
    env[i]=wq+aq;
    if(wa+da>0){atomicAdd(sums,wq);atomicAdd(sums+1,aq);atomicAdd(sums+2,wa);atomicAdd(sums+3,da);}
}
