// Equal and opposite heat flux on each face. Layout matches the existing enthalpy array.
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <cmath>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void degrees(int cells,int n,double k,const double*f,double*deg){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=cells||f[i]<=0)return;
 int stride[3]={1,n,n*n};double val=0;
 for(int s:stride){int pos=i/s%n;if(pos)val+=k*fmin(f[i],f[i-s]);if(pos+1<n)val+=k*fmin(f[i],f[i+s]);}
 deg[i]=val;
}
__global__ void flux(int cells,int n,double k,double ds,const double*f,const double*m,const double*H,
                     const double*deg,const double*env,double*q){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=cells||f[i]<=0)return;
 double value=env[i];
 if(m[i]>0){int stride[3]={1,n,n*n};double Ti=fmin(0.,H[i]/(2100*m[i]));
  double cap_i=2100*m[i]/(ds*fmax(deg[i],1.e-20));
  for(int s:stride){int pos=i/s%n;for(int sign=-1;sign<=1;sign+=2){
   if((sign<0&&pos==0)||(sign>0&&pos+1==n))continue;
   int j=i+sign*s;if(m[j]<=0)continue;
   double coeff=k*fmin(f[i],f[j])*fmin(1.,fmin(cap_i,2100*m[j]/(ds*fmax(deg[j],1.e-20))));
   value+=coeff*(fmin(0.,H[j]/(2100*m[j]))-Ti);
  }}
 }
 q[i]=value;
}
__global__ void update(int cells,double ds,const double*f,double*m,double*H,const double*q,double*excess){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=cells||f[i]<=0)return;
 double h=H[i]+q[i]*ds;
 if(h>0){double dm=fmin(m[i],h/333500.);m[i]-=dm;h-=dm*333500.;if(m[i]==0){excess[i]+=h;h=0;}}
 H[i]=h;
}
extern "C" void prism_conduction(int n,double dx,double dt,const double*f,double*m,double*H,const double*env,double*out){
 int N=n*n*n;size_t bytes=size_t(N)*sizeof(double);
 static double*buf=nullptr;static int saved=0;
 if(saved!=N){if(buf)ck(cudaFree(buf));ck(cudaMalloc(&buf,7*bytes));saved=N;}
 double *df=buf,*dm=df+N,*dh=dm+N,*de=dh+N,*dg=de+N,*dq=dg+N,*extra=dq+N;
 double before=0;for(int i=0;i<N;i++)before+=m[i];
 for(auto pair:std::vector<std::pair<double*,const double*>>{{df,f},{dm,m},{dh,H},{de,env}})ck(cudaMemcpy(pair.first,pair.second,bytes,cudaMemcpyHostToDevice));
 ck(cudaMemset(extra,0,bytes));int blocks=(N+255)/256;
 degrees<<<blocks,256>>>(N,n,2.2*dx,df,dg);
 int sub=std::max(1,int(ceil(dt/(.09*917*2100*dx*dx/2.2))));double ds=dt/sub;
 for(int j=0;j<sub;j++){flux<<<blocks,256>>>(N,n,2.2*dx,ds,df,dm,dh,dg,de,dq);update<<<blocks,256>>>(N,ds,df,dm,dh,dq,extra);}
 ck(cudaGetLastError());ck(cudaMemcpy(m,dm,bytes,cudaMemcpyDeviceToHost));ck(cudaMemcpy(H,dh,bytes,cudaMemcpyDeviceToHost));
 std::vector<double> e(N);ck(cudaMemcpy(e.data(),extra,bytes,cudaMemcpyDeviceToHost));
 double after=0,overflow=0;for(int i=0;i<N;i++){after+=m[i];overflow+=e[i];}
 out[0]=before-after;out[1]=overflow;
}
