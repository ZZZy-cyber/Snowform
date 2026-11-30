#include <cuda_runtime.h>
#include "material.cuh"
#include "kinematics.cuh"
#include <stdint.h>

// The occupancy mask belongs to the currently restored reference lattice.
__device__ const unsigned char* absent_material=nullptr;
__device__ __forceinline__ bool absent(int i){return absent_material && absent_material[i];}
extern "C" int set_absent_gpu(const unsigned char* mask){
    return cudaMemcpyToSymbol(absent_material,&mask,sizeof(mask));
}

struct GridSpec { int lo[3], dim[3]; double h; };
__device__ void add3(double* a,V b){atomicAdd(a,b.x);atomicAdd(a+1,b.y);atomicAdd(a+2,b.z);}
__device__ void add_failure(int* first,int p){atomicMin(first,p);}
__global__ void trial_kernel(int n,const double* F,const double* card,double* H,double* out,int* first){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    if(absent(p)){for(int j=0;j<50;j++)out[50LL*p+j]=0.;out[50LL*p+33]=1.;return;}
    double m[12];for(int k=0;k<12;k++)m[k]=card[k];
    double intact=1.-H[16*p+14];m[8]*=.35+.65*intact*intact;
    if(!snow28::trial(F+9*p,m,H+16*p,out+50*p))add_failure(first,p);
}
__global__ void damage_kernel(int n,const double* eq,const double* card,double* H,double* out,int* first){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<n && !absent(p) && !snow28::damage(eq[p],card,H+16*p,out+50*p,.01))add_failure(first,p);
}
struct Shape {
    int b[3]; double f[3],w[3][3],d[3][3];bool valid=true;
    __device__ Shape(V x,GridSpec g){
        for(int a=0;a<3;a++){double q=x[a]/g.h;
            if(!isfinite(q)||fabs(q)>1.e8){valid=false;return;}
            int l=(int)floor(q-.5); b[a]=l-g.lo[a]; f[a]=q-l;
            if(b[a]<0||b[a]+2>=g.dim[a]){valid=false;return;}
            moments(f[a],w[a],d[a]);
        }
    }
    __device__ int id(int a,int b1,int c,GridSpec g){return ((b[0]+a)*g.dim[1]+b[1]+b1)*g.dim[2]+b[2]+c;}
    __device__ double value(int a,int b,int c){return w[0][a]*w[1][b]*w[2][c];}
    __device__ V grad(int a,int b,int c,double h){return V{d[0][a]*w[1][b]*w[2][c],w[0][a]*d[1][b]*w[2][c],w[0][a]*w[1][b]*d[2][c]}*(1/h);}
    __device__ V offset(int a,int b,int c,double h){return V{a-f[0],b-f[1],c-f[2]}*h;}
};
__global__ void p2g_kernel(int n,GridSpec g,const double* x,const double* v,const double* C,
        const double* V0,double rho,const double* out,const double* external,const int* slot,double* nodes,int* first){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    if(absent(p))return;
    Shape sh(rd(x+3*p),g);if(!sh.valid){add_failure(first,p);return;}
    V vp=rd(v+3*p),force=rd(external+3*p);double m=V0[p]*rho;
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        double w=sh.value(a,b,c);if(w<=1.e-25)continue;
        int k=slot?slot[27*p+9*a+3*b+c]:sh.id(a,b,c,g);
        double* node=nodes+10LL*k;
        atomicAdd(node,m*w);add3(node+1,(vp+mv(C+9*p,sh.offset(a,b,c,g.h)))*(m*w));
        add3(node+4,mv(out+50LL*p,sh.grad(a,b,c,g.h))*(-V0[p]));add3(node+7,force*w);
    }
}
__global__ void grid_kernel(int n,double dt,double* nodes){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    double* q=nodes+i*10LL;
    if(q[0]>0)wr(q+1,(rd(q+1)+(rd(q+4)+rd(q+7))*dt)*(1/q[0]));
}
#include "opening_rate.cuh"
#include "facet_ligament.cuh"
#include "open_compliance.cuh"
__global__ void g2p_kernel(int n,GridSpec g,double dt,double* x,double* v,double* C,double* F,
        const int* slot,const double* nodes,int* first,const double* open=nullptr,const double* state=nullptr,
        const double* mass=nullptr,double* history=nullptr,const double* H=nullptr,const double* card=nullptr){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    if(absent(p))return;
    V xp=rd(x+3*p),vp{};Shape sh(xp,g);if(!sh.valid){add_failure(first,p);return;}
    double L[9]={},cp[9]={};
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        double w=sh.value(a,b,c);if(w<=1.e-25)continue;
        int i=slot?slot[27*p+9*a+3*b+c]:sh.id(a,b,c,g);
        V u=rd(nodes+10LL*i+1);vp+=u*w;
        V r=sh.offset(a,b,c,g.h)*(w*4/(g.h*g.h));V d=sh.grad(a,b,c,g.h);
        for(int j=0;j<3;j++)for(int k=0;k<3;k++){cp[j*3+k]+=u[j]*r[k];L[j*3+k]+=u[j]*d[k];}
    }
    bool gap_motion=false;
    if(open){
        const double* row=open+9LL*p;V normal=rd(row);
        if(dot(normal,normal)>0.){
            double rate=opening_speed(L,normal,rd(row+3),rd(row+6));
            if(H)gap_motion=rate>0.;
            else split_open_rate(L,cp,normal,rate,state+50LL*p,history+2LL*p,dt,g.h,mass[p]);
        }
    }
    double before[9];
    if(gap_motion)for(int i=0;i<9;i++)before[i]=F[9LL*p+i];
    if(!advanceF(F+9*p,L,dt)){add_failure(first,p);return;}
    if(gap_motion && !open_compliance(before,F+9LL*p,H+16LL*p,card,history+2LL*p)){add_failure(first,p);return;}
    wr(x+3*p,xp+vp*dt);wr(v+3*p,vp);for(int k=0;k<9;k++)C[9*p+k]=cp[k];
}

#define LAUNCH(N,F,...) F<<<((N)+127)/128,128>>>(N,__VA_ARGS__); return cudaGetLastError()
extern "C" int trial_gpu(int n,const double*f,const double*m,double*h,double*o,int*bad){LAUNCH(n,trial_kernel,f,m,h,o,bad);}
extern "C" int damage_gpu(int n,const double*e,const double*m,double*h,double*o,int*bad){LAUNCH(n,damage_kernel,e,m,h,o,bad);}
extern "C" int p2g_gpu(int n,GridSpec g,const double*x,const double*v,const double*c,const double*vol,double rho,
    const double*o,const double*ext,const int*slot,double*grid,int*bad){LAUNCH(n,p2g_kernel,g,x,v,c,vol,rho,o,ext,slot,grid,bad);}
extern "C" int grid_gpu(int n,double dt,double*grid){LAUNCH(n,grid_kernel,dt,grid);}
extern "C" int g2p_gpu(int n,GridSpec g,double dt,double*x,double*v,double*c,double*f,const int*slot,const double*grid,int*bad){LAUNCH(n,g2p_kernel,g,dt,x,v,c,f,slot,grid,bad);}
extern "C" int g2p_open_gpu(int n,GridSpec g,double dt,double*x,double*v,double*c,double*f,const int*slot,const double*grid,int*bad,
        const double*open,const double*state,const double*mass,double*hist){LAUNCH(n,g2p_kernel,g,dt,x,v,c,f,slot,grid,bad,open,state,mass,hist);}
extern "C" int g2p_comp_gpu(int n,GridSpec g,double dt,double*x,double*v,double*c,double*f,const int*slot,const double*grid,int*bad,
        const double*open,const double*state,const double*mass,double*hist,const double*H,const double*card){
    LAUNCH(n,g2p_kernel,g,dt,x,v,c,f,slot,grid,bad,open,state,mass,hist,H,card);
}
#include "neighbor.cuh"
#include "contact.cuh"


#include "drive_tile.cuh"

#include "drive_paths.cuh"

#include "quadrature_cache.cuh"

#include "fracture_contact.cuh"

#include "stencils.cuh"

#include "partition.cuh"

#include "batch_pair.cuh"

#include "ridge_screen.cuh"

#include "wall_sweep.cuh"
#include "atlas_graph.cuh"
#include "contact_schedule.cuh"
#include "open_slots.cuh"
#include "parallel_color.cuh"
