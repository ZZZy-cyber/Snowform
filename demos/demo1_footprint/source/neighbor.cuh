// Exact reference-volume two-hop quadrature on projected columns. No stored pair matrix.
struct Columns {
    int nx,ny,nz; double hx,hy,curvature;
    const double *xy,*dz,*vol,*roof;
    const long long *broken,*occluded; int nb,no;
    const int *component;
    __device__ V pos(int p)const{int c=p/nz;return {xy[2*c],xy[2*c+1],(p%nz+.5)*dz[c]};}
    __device__ bool cut(int a,int b,const long long* keys,int count)const{
        if(!count)return false;
        long long key=(long long)min(a,b)*(nx*ny*nz)+max(a,b);
        int l=0,h=count;while(l<h){int mid=l+(h-l)/2;if(keys[mid]<key)l=mid+1;else h=mid;}
        return l<count && keys[l]==key;
    }
    __device__ double link(int i,int j,V a,V b,double &tail) const{
        tail=1.; if(absent(i)||absent(j))return 0.; if(i==j)return 1.;
        double dx=a.x-b.x,dy=a.y-b.y;
        if(fmin(roof[i/nz]-a.z,roof[j/nz]-b.z)<=curvature*(dx*dx+dy*dy)/8)return 0.;
        V v=a-b;double r2=dot(v,v)/(.003*.003);
        if(r2>=1.)return 0.;
        double t=fmax(0.,(sqrt(r2)-.5)*2.);tail=1.-.25*t*t*(3.-2.*t);
        if(cut(i,j,broken,nb))tail=0.;
        return (1.-r2)*(1.-r2);
    }
};
template<class Func> __device__ void ball(const Columns& q,int center,V x,double R,Func func){
    int c=center/q.nz, ix=c/q.ny,iy=c%q.ny;
    int bx=(int)ceil(R/q.hx)+1,by=(int)ceil(R/q.hy)+1;
    for(int i=max(0,ix-bx);i<=min(q.nx-1,ix+bx);i++)
    for(int j=max(0,iy-by);j<=min(q.ny-1,iy+by);j++){
        int col=i*q.ny+j;
        double dx=q.xy[2*col]-x.x,dy=q.xy[2*col+1]-x.y;
        double rem=R*R-dx*dx-dy*dy;if(rem<=0)continue;
        double z=sqrt(rem);
        int k0=max(0,(int)floor((x.z-z)/q.dz[col]-.5));
        int k1=min(q.nz-1,(int)ceil((x.z+z)/q.dz[col]-.5));
        for(int k=k0;k<=k1;k++){
            int p=col*q.nz+k;V y=q.pos(p);double dz=y.z-x.z;
            double r2=dx*dx+dy*dy+dz*dz;
            if(r2<R*R && !absent(p))func(p,y,r2);
        }
    }
}
__global__ void nonlocal_kernel_gpu(int n,Columns q,const int* ids,const double* local,const double* H,double* result){
    int u=blockIdx.x*blockDim.x+threadIdx.x;if(u>=n)return;int i=ids?ids[u]:u;
    if(absent(i)){result[u]=0.;return;}
    V xi=q.pos(i);double total=0,change=0;const double radius=.005;
    ball(q,i,xi,radius,[&](int j,V xj,double r2){
        if((q.component && q.component[i]!=q.component[j]) || q.cut(i,j,q.occluded,q.no))return;
        double reference=0,alive=0;
        ball(q,i,xi,.003,[&](int k,V xk,double){
            double a,b;double wik=q.link(i,k,xi,xk,a);if(wik==0)return;
            double wkj=q.link(k,j,xk,xj,b);double ref=wik*wkj*q.vol[k/q.nz];
            reference+=ref;alive+=ref*a*b;
        });
        if(reference==0)return;
        double w=1.-r2/(radius*radius);
        w*=w*q.vol[j/q.nz]*fmin(1.,alive/reference);
        double g=1.-H[16LL*j+14];change+=w*g*g*(local[j]-local[i]);total+=w;
    });
    result[u]=total>0?fmax(0.,local[i]+change/total):NAN;
}
extern "C" int drive_gpu(int n,Columns q,const int* ids,const double* local,const double* H,double* result){
    LAUNCH(n,nonlocal_kernel_gpu,q,ids,local,H,result);
}

