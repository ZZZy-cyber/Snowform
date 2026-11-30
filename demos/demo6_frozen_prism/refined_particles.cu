// Double-precision MAC face transfers. Rigid contacts and pressure use the shared solver.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
static void check(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"CUDA transfer: %s\n",cudaGetErrorString(e));std::abort();}}
template<class T> struct Buffer{
 T* p=nullptr;size_t capacity=0;
 void need(size_t n){if(n>capacity){if(p)check(cudaFree(p));check(cudaMalloc(&p,n*sizeof(T)));capacity=n;}}
 void put(const T* h,size_t n){need(n);check(cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice));}
 void get(T* h,size_t n){check(cudaMemcpy(h,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
 void zero(size_t n){need(n);check(cudaMemset(p,0,n*sizeof(T)));}
};
namespace {
Buffer<float> particles;
Buffer<double> moments,weights,gathered;
Buffer<int> counts,invalid;
template<bool scatter> __global__ void transfer(int n,int sx,int cells,double h,const float* markers,
        double* a,double* b,int* count,double* sample,int* bad){
 int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n)return;
 const int ny=int(llround(.19/h))+4;
 double x[3]={(markers[6*id]+.5*(sx-4)*h)/h+2,(markers[6*id+1]+.095)/h+2,(markers[6*id+2]-.005)/h+2};
 // Validate the full staggered interpolation stencil before constructing any address.
 const int dims[3]={sx,ny,cells/(sx*ny)};
 for(int j=0;j<3;j++)if(!(x[j]>=.5 && x[j]<dims[j]-1)){
   atomicMin(bad,id);return;
 }
 if(scatter)atomicAdd(count+int(floor(x[0]))+sx*(int(floor(x[1]))+ny*int(floor(x[2]))),1);
 for(int t=0;t<3;t++){
   int ij[3];double frac[3];for(int j=0;j<3;j++){double v=x[j]-(j==t?0.:.5);ij[j]=int(floor(v));frac[j]=v-ij[j];}
   int base=t*cells+ij[0]+sx*(ij[1]+ny*ij[2]);double u=0,delta=0;
   for(int k=0;k<2;k++)for(int j=0;j<2;j++)for(int i=0;i<2;i++){
     double w=(i?frac[0]:1-frac[0])*(j?frac[1]:1-frac[1])*(k?frac[2]:1-frac[2]);
     int p=base+i+sx*(j+ny*k);
     if(scatter){atomicAdd(a+p,w*markers[6*id+3+t]);atomicAdd(b+p,w);}
     else{u+=w*a[p];delta+=w*(a[p]-b[p]);}
   }
   if(!scatter){sample[6*id+t]=u;sample[6*id+3+t]=delta;}
 }
}
}
void check_markers(){
 int bad;invalid.get(&bad,1);
 if(bad!=2147483647){std::fprintf(stderr,"Invalid MAC transfer coordinate at marker %d\n",bad);std::abort();}
}
extern "C" void prism_scatter(int n,int sx,int m,double h,const float* p,int* count,double** u,double** w){
 particles.put(p,6ull*n);moments.zero(3ull*m);weights.zero(3ull*m);counts.zero(m);
 int ok=2147483647;invalid.put(&ok,1);
 transfer<true><<<(n+255)/256,256>>>(n,sx,m,h,particles.p,moments.p,weights.p,counts.p,nullptr,invalid.p);check(cudaGetLastError());check_markers();
 counts.get(count,m);
 for(int k=0;k<3;k++){check(cudaMemcpy(u[k],moments.p+k*m,m*sizeof(double),cudaMemcpyDeviceToHost));check(cudaMemcpy(w[k],weights.p+k*m,m*sizeof(double),cudaMemcpyDeviceToHost));}
}
extern "C" void prism_gather(int n,int sx,int m,double h,double** u,double** old,double* result){
 gathered.need(6ull*n);for(int k=0;k<3;k++){check(cudaMemcpy(moments.p+k*m,u[k],m*sizeof(double),cudaMemcpyHostToDevice));check(cudaMemcpy(weights.p+k*m,old[k],m*sizeof(double),cudaMemcpyHostToDevice));}
 transfer<false><<<(n+255)/256,256>>>(n,sx,m,h,particles.p,moments.p,weights.p,nullptr,gathered.p,invalid.p);check(cudaGetLastError());check_markers();gathered.get(result,6ull*n);
}
