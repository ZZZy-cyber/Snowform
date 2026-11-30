// Aggregation V-cycle for pressure PCG. The exact rigid Schur term stays in the outer operator.
#include "resident_pcg.cu"
#include <vector>
struct Shape{int x,y,z; int size() const{return x*y*z;}};
struct Level{
 Shape grid;int n;const int* nb;const double* w;const double* diag;
 double *rhs,*x,*tmp;int *parent;
};
static void checked(cudaError_t e){if(e!=cudaSuccess)throw e;}
struct Arena{
 std::vector<void*> ptrs;std::vector<size_t> bytes;size_t pos=0;
 template<class T>T* get(size_t n){
  if(pos==ptrs.size()){ptrs.push_back(nullptr);bytes.push_back(0);}
  if(n*sizeof(T)>bytes[pos]){checked(cudaFree(ptrs[pos]));checked(cudaMalloc(&ptrs[pos],n*sizeof(T)));bytes[pos]=n*sizeof(T);}
  return static_cast<T*>(ptrs[pos++]);
 }
};
__global__ void parents(int n,Shape s,Shape c,const int* ids,int* parent){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int q=ids?ids[i]:i;parent[i]=(q%s.x)/2+c.x*((q/s.x%s.y)/2+c.y*(q/(s.x*s.y)/2));
}
// Galerkin coarse stencil, summing the eight children's external face coefficients.
// Dry holes contribute no degree of freedom; Dirichlet leakage remains in the diagonal.
__global__ void coarsen(Level f,Shape c,const int* dense,int* nb,double* w,double* diag){
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=c.x*c.y*c.z;if(i>=n)return;
 int cx=i%c.x,cy=i/c.x%c.y,cz=i/(c.x*c.y);
 double wav[6]={},dd=0.;
 for(int z=2*cz;z<min(f.grid.z,2*cz+2);z++)
 for(int y=2*cy;y<min(f.grid.y,2*cy+2);y++)
 for(int x=2*cx;x<min(f.grid.x,2*cx+2);x++){
   int id=x+f.grid.x*(y+f.grid.y*z);int j=dense?dense[id]:id;
   if(j<0 || f.diag[j]<=0.)continue;
   dd+=f.diag[j];
   for(int b=0;b<6;b++){
    int k=f.nb[b*f.n+j];
    if(k<0)continue;
    double a=f.w[b*f.n+j];
    if(f.parent[k]==i)dd-=a;else wav[b]+=a;
   }
 }
 int stride[3]={1,c.x,c.x*c.y};diag[i]=dd;
 for(int b=0;b<6;b++){w[b*n+i]=wav[b];nb[b*n+i]=wav[b]>0?i+(b%2?1:-1)*stride[b/2]:-1;}
}
__global__ void relax(Level f,const double* rhs,const double* in,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=f.n)return;double v=rhs[i];
 if(in){for(int b=0;b<6;b++){int j=f.nb[b*f.n+i];if(j>=0)v+=f.w[b*f.n+i]*in[j];}}
 out[i]=f.diag[i]>1e-14?(.70*v/f.diag[i]+(in?.30*in[i]:0.)):0.;
}
__global__ void restrict_res(Level f,Shape c,const int* dense,const double* rhs,const double* x,double* coarse){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=c.x*c.y*c.z)return;
 double sum=0.;int cx=i%c.x,cy=i/c.x%c.y,cz=i/(c.x*c.y);
 for(int z=2*cz;z<min(f.grid.z,2*cz+2);z++)
 for(int y=2*cy;y<min(f.grid.y,2*cy+2);y++)
 for(int a=2*cx;a<min(f.grid.x,2*cx+2);a++){
  int p=a+f.grid.x*(y+f.grid.y*z);int j=dense?dense[p]:p;if(j<0||f.diag[j]<=0.)continue;
  double v=rhs[j]-f.diag[j]*x[j];
  for(int b=0;b<6;b++){int k=f.nb[b*f.n+j];if(k>=0)v+=f.w[b*f.n+j]*x[k];}
  sum+=v;
 }
 coarse[i]=sum;
}
__global__ void prolong(int n,const int* map,const double* co,double* x){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=co[map[i]];
}
__global__ void update_xr(int n,double* x,double* r,const double* p,const double* y,const double* state){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){x[i]+=state[2]*p[i];r[i]-=state[2]*y[i];}
}
__global__ void rz_dot(int n,const double* r,const double* z,double* partial){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double rr=0.,rz=0.;
 if(i<n){rr=r[i]*r[i];rz=r[i]*z[i];}double a=group_sum(rz),b=group_sum(rr);
 if(!threadIdx.x){partial[blockIdx.x]=a;partial[gridDim.x+blockIdx.x]=b;}
}
__global__ void update_dir(int n,const double* z,double* p,const double* state){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=z[i]+state[3]*p[i];
}
void vcycle(std::vector<Level>& levels,int i,const int* dense,const double* rhs,cudaStream_t s){
 Level f=levels[i];int blocks=(f.n+255)/256;
 relax<<<blocks,256,0,s>>>(f,rhs,nullptr,f.x);
 if(i+1==levels.size()){
  for(int j=0;j<8;j++){relax<<<blocks,256,0,s>>>(f,rhs,f.x,f.tmp);relax<<<blocks,256,0,s>>>(f,rhs,f.tmp,f.x);}
  return;
 }
 Level c=levels[i+1];
 restrict_res<<<(c.n+255)/256,256,0,s>>>(f,c.grid,dense,rhs,f.x,c.rhs);
 vcycle(levels,i+1,nullptr,c.rhs,s);
 prolong<<<blocks,256,0,s>>>(f.n,f.parent,c.x,f.x);
 relax<<<blocks,256,0,s>>>(f,rhs,f.x,f.tmp);
 checked(cudaMemcpyAsync(f.x,f.tmp,f.n*sizeof(double),cudaMemcpyDeviceToDevice,s));
}
extern "C" int mgpcg(int X,int Y,int Z,int n,int nw,const int* ids,const int* dense,const int* nb,const double* off,const double* diag,const int* row,const int* wi,const double* W,const double* M,double* x,double* r,double tol,int* it){
 static Arena a; a.pos=0;cudaStream_t s=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exe=nullptr;
 try{
  checked(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));int N=(n+255)/256,S=std::max(1,(nw+255)/256);
  std::vector<Level> lv;Shape shape{X,Y,Z};
  lv.push_back({shape,n,nb,off,diag,nullptr,a.get<double>(n),a.get<double>(n),nullptr});
  while(lv.back().grid.size()>128){
   auto &f=lv.back();Shape g=f.grid,c{(g.x+1)/2,(g.y+1)/2,(g.z+1)/2};
   int nc=c.size();f.parent=a.get<int>(f.n);
   parents<<<(f.n+255)/256,256,0,s>>>(f.n,g,c,lv.size()==1?ids:nullptr,f.parent);
   int* cn=a.get<int>(6*nc);double *cw=a.get<double>(6*nc),*cd=a.get<double>(nc);
   coarsen<<<(nc+255)/256,256,0,s>>>(f,c,lv.size()==1?dense:nullptr,cn,cw,cd);
   lv.push_back({c,nc,cn,cw,cd,a.get<double>(nc),a.get<double>(nc),a.get<double>(nc),nullptr});
  }
  double *p=a.get<double>(n),*y=a.get<double>(n),*parts=a.get<double>(2*N),*wet=a.get<double>(6*S),*coeff=a.get<double>(6),*state=a.get<double>(4);
  auto z=lv[0].x;checked(cudaMemsetAsync(state,0,4*sizeof(double),s));
  vcycle(lv,0,dense,r,s);checked(cudaMemcpyAsync(p,z,n*sizeof(double),cudaMemcpyDeviceToDevice,s));
  rz_dot<<<N,256,0,s>>>(n,r,z,parts);sum_beta<<<1,256,0,s>>>(N,parts,state);
  checked(cudaStreamSynchronize(s));
  checked(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
  for(int j=0;j<3;j++){
   wet_product<<<S,256,0,s>>>(nw,wi,W,p,wet);rigid_coeff<<<1,256,0,s>>>(S,wet,M,coeff);
   operator_dot<<<N,256,0,s>>>(n,nb,off,diag,row,W,coeff,p,y,parts);sum_alpha<<<1,256,0,s>>>(N,parts,state,tol);
   update_xr<<<N,256,0,s>>>(n,x,r,p,y,state);vcycle(lv,0,dense,r,s);
   rz_dot<<<N,256,0,s>>>(n,r,z,parts);sum_beta<<<1,256,0,s>>>(N,parts,state);
   update_dir<<<N,256,0,s>>>(n,z,p,state);
  }
  checked(cudaStreamEndCapture(s,&graph));checked(cudaGraphInstantiate(&exe,graph,0));
  for(*it=0;*it<1200;){
    checked(cudaGraphLaunch(exe,s));double rr;
    checked(cudaMemcpyAsync(&rr,state+1,sizeof(double),cudaMemcpyDeviceToHost,s));checked(cudaStreamSynchronize(s));
    *it+=3;if(rr<=tol)break;
  }
  checked(cudaGraphExecDestroy(exe));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(s));return 0;
 }catch(cudaError_t e){if(exe)cudaGraphExecDestroy(exe);if(graph)cudaGraphDestroy(graph);if(s)cudaStreamDestroy(s);return (int)e;}
}
