// At d=1 the complementary elasticity has a flat tensile branch. Its
// exact slack is plus/E. Along this branch reducing slack leaves BOTH tau
// and stored energy unchanged. Apply only on a geometrically open cut.
__device__ bool free_stretch(const double* f,const double* hist,const double* card,
                            snow28::Matrix& basis,snow28::Vec& slack,double& energy){
    using namespace snow28;
    Matrix F,A;
    for(int k=0;k<9;k++){F[k]=f[k];A[k]=hist[k];}
    double J=det(f);
    if(!(J>0.))return false;
    Vec ev,dev;
    principal(product(product(F,A),transpose(F)),basis,ev);
    for(int k=0;k<3;k++){
        if(!(ev[k]>0.))return false;
        dev[k]=.5*log(ev[k]);
    }
    double mean=sum(dev)/3.;
    for(auto& e:dev)e-=mean;
    double E=card[1],nu=card[2],G=E/(2*(1+nu)),lam=E*nu/((1+nu)*(1-2*nu));
    Split s=split(dev,log(J)+hist[9],G,lam,1.);
    for(int k=0;k<3;k++)slack[k]=s.plus[k]/E;
    energy=s.u;
    return true;
}
__device__ bool open_compliance(const double* before,double* f,const double* H,const double* card,double* ledger){
    double J=det(f),old=det(before),lock=card[0]/585.;
    if(H[14]<1. || !(J>old && J>lock))return true;
    using namespace snow28;
    Matrix basis;Vec prior,trial;double energy;
    if(!free_stretch(before,H,card,basis,prior,energy) || !free_stretch(f,H,card,basis,trial,energy))return false;
    // Ordered principal values are continuous at a repeated eigenvalue.
    int a[3]={0,1,2},b[3]={0,1,2};
    for(int i=0;i<2;i++)for(int j=i+1;j<3;j++){
        if(prior[a[i]]>prior[a[j]]){int t=a[i];a[i]=a[j];a[j]=t;}
        if(trial[b[i]]>trial[b[j]]){int t=b[i];b[i]=b[j];b[j]=t;}
    }
    Vec released{};double sumr=0.;
    for(int i=0;i<3;i++){int k=b[i];released[k]=fmax(0.,trial[k]-prior[a[i]]);sumr+=released[k];}
    if(!(sumr>0))return true;
    // Remove only NEW kinematic dilation, above packing. Preserve isochoric
    // shear, every compressive mode, and the entire old checkpoint strain.
    double delta=fmin(sumr,log(J/fmax(old,lock)));
    for(int k=0;k<3;k++)released[k]=exp(-delta*released[k]/sumr);
    Matrix left=reconstruct(basis,released),F;
    for(int k=0;k<9;k++)F[k]=f[k];
    F=product(left,F);for(int k=0;k<9;k++)f[k]=F[k];
    ledger[0]+=delta;
    return true;
}
__global__ void compliance_coupon_kernel(int n,const double* old,double* f,const double* H,
    const double* card,double* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    double* r=result+4*i;const double* hist=H+16*i;snow28::Matrix basis;snow28::Vec slack;
    double a=0,b=0;
    bool ok=free_stretch(f+9*i,hist,card,basis,slack,a) &&
        open_compliance(old+9*i,f+9*i,hist,card,r) && free_stretch(f+9*i,hist,card,basis,slack,b);
    r[1]=a;r[2]=b;r[3]=ok?1.:0.;
}
extern "C" int compliance_coupon_gpu(int n,const double* old,double* f,const double* H,const double* card,double* r){
    compliance_coupon_kernel<<<(n+127)/128,128>>>(n,old,f,H,card,r);return cudaGetLastError();
}

