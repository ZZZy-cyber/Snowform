// GPU-only Jacobi-PCG for the cut-cell Laplacian plus its 6-DOF rigid Schur term.
// Reductions and their consumers stay on the same CUDA stream throughout a batch.
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
static constexpr int block=256;
__device__ double group_sum(double a){
    __shared__ double groups[8];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xffffffff,a,d);
    if(!lane)groups[warp]=a;
    __syncthreads();
    a=threadIdx.x<8?groups[lane]:0.;
    if(warp==0)for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xffffffff,a,d);
    __syncthreads();return a;
}
__global__ void wet_product(int n,const int* ids,const double* w,const double* p,double* partial){
    int i=blockIdx.x*blockDim.x+threadIdx.x;double v=i<n?p[ids[i]]:0;
    for(int j=0;j<6;j++){
        double a=group_sum(i<n?v*w[6*i+j]:0.);
        if(!threadIdx.x)partial[6*blockIdx.x+j]=a;
    }
}
__global__ void rigid_coeff(int blocks,const double* partial,const double* m,double* coeff){
    int i=threadIdx.x;__shared__ double v[6];
    for(int j=0;j<6;j++){
        double val=0.;for(int b=i;b<blocks;b+=blockDim.x)val+=partial[6*b+j];
        double sum=group_sum(val);if(!i)v[j]=sum;
    }
    __syncthreads();
    if(i<6){double y=0;for(int j=0;j<6;j++)y+=m[6*i+j]*v[j];coeff[i]=y;}
}
__global__ void operator_dot(int n,const int* nb,const double* off,const double* diag,
    const int* row,const double* W,const double* coeff,const double* p,double* y,double* partial){
    int i=blockIdx.x*blockDim.x+threadIdx.x;double d=0;
    if(i<n){double val=diag[i]*p[i];
        for(int j=0;j<6;j++){int k=nb[j*n+i];if(k>=0)val-=off[j*n+i]*p[k];}
        int wi=row[i];if(wi>=0)for(int j=0;j<6;j++)val+=W[6*wi+j]*coeff[j];
        y[i]=val;d=p[i]*val;
    }
    double sum=group_sum(d);if(!threadIdx.x)partial[blockIdx.x]=sum;
}
__global__ void sum_alpha(int blocks,const double* partial,double* state,double tol){
    double a=0;for(int i=threadIdx.x;i<blocks;i+=blockDim.x)a+=partial[i];a=group_sum(a);
    if(!threadIdx.x)state[2]=state[1]>tol&&a>1e-30?state[0]/a:0.;
}
__global__ void advance(int n,const double* inv,double* x,double* r,const double* p,const double* y,
    const double* state,double* partial){
    int i=blockIdx.x*blockDim.x+threadIdx.x;double rr=0,rz=0;
    if(i<n){double alpha=state[2],v=r[i]-alpha*y[i];x[i]+=alpha*p[i];r[i]=v;rr=v*v;rz=rr*inv[i];}
    double a=group_sum(rz),b=group_sum(rr);
    if(!threadIdx.x){partial[blockIdx.x]=a;partial[gridDim.x+blockIdx.x]=b;}
}
__global__ void sum_beta(int blocks,const double* partial,double* state){
    double a=0.,b=0.;for(int i=threadIdx.x;i<blocks;i+=blockDim.x){a+=partial[i];b+=partial[blocks+i];}
    a=group_sum(a);b=group_sum(b);
    if(!threadIdx.x){state[3]=a/fmax(state[0],1e-30);state[0]=a;state[1]=b;}
}
__global__ void direction(int n,const double* inv,const double* r,double* p,const double* state){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=inv[i]*r[i]+state[3]*p[i];
}
extern "C" int resident_pcg(int n,int nw,const int* nb,const double* off,const double* diag,const int* row,
    const int* wi,const double* W,const double* M,const double* inv,double* x,double* r,double* p,double* y,
    double* partial,double* wetpartial,double* coeff,double* state,double tol,int* it){
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t executable;
    auto ok=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);if(ok!=cudaSuccess)return ok;
    int N=(n+block-1)/block,S=std::max(1,(nw+block-1)/block);
    // Inputs are produced on the CuPy stream, synchronized once by the caller.
    if((ok=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal))!=cudaSuccess)return ok;
    for(int j=0;j<8;j++){
        wet_product<<<S,block,0,stream>>>(nw,wi,W,p,wetpartial);
        rigid_coeff<<<1,block,0,stream>>>(S,wetpartial,M,coeff);
        operator_dot<<<N,block,0,stream>>>(n,nb,off,diag,row,W,coeff,p,y,partial);
        sum_alpha<<<1,block,0,stream>>>(N,partial,state,tol);
        advance<<<N,block,0,stream>>>(n,inv,x,r,p,y,state,partial);
        sum_beta<<<1,block,0,stream>>>(N,partial,state);
        direction<<<N,block,0,stream>>>(n,inv,r,p,state);
    }
    if((ok=cudaStreamEndCapture(stream,&graph))!=cudaSuccess)return ok;
    if((ok=cudaGraphInstantiate(&executable,graph,0))!=cudaSuccess)return ok;
    double rr;for(*it=0;*it<1200;){
        if((ok=cudaGraphLaunch(executable,stream))!=cudaSuccess)break;
        if((ok=cudaMemcpyAsync(&rr,state+1,sizeof(double),cudaMemcpyDeviceToHost,stream))!=cudaSuccess)break;
        if((ok=cudaStreamSynchronize(stream))!=cudaSuccess)break;
        *it+=8;if(rr<=tol)break;
    }
    cudaGraphExecDestroy(executable);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return ok;
}
