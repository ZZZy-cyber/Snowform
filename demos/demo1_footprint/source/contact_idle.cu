// Contact-only overlay. Compile against the generated kinematics header of the running release.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "kinematics.cuh"
namespace cg = cooperative_groups;
struct PairState { int n,id[54]; double a[54],inv,gap,jn; V normal,jt; };
extern "C" int idle_pair_size(){return sizeof(PairState);}

// Preserve the existing color order, launch one warp per constraint, and use
// register shuffles to read ids. A zero normal and tangent multiplier cannot
// transmit a Coulomb impulse when the free normal step remains non-compressive.
template<bool cooperative, bool sleep_rows>
__global__ void idle_sweep(int colors,const int* offsets,const int* order,PairState* rows,
                           double* grid,double dt,double mu,double* work,int* touched, int* stamps, int* sleeping, int epoch){
    constexpr int nw=8;
    __shared__ V velocities[nw][54];
    __shared__ double weights[nw][54];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int worker=blockIdx.x*nw+warp;
    for(int color=0;color<colors;++color){
        for(int i=offsets[color]+worker;i<offsets[color+1];i+=gridDim.x*nw){
            int row=order[i]; PairState &r=rows[row];
            int n=r.n;
            if constexpr(sleep_rows){
                int last=sleeping[row];
                if(last>0){
                    bool dirty=false;
                    for(int j=lane;j<n;j+=32)dirty|=stamps[r.id[j]]>last;
                    if(!__any_sync(0xffffffff,dirty))continue;
                }
            }
            for(int j=lane;j<n;j+=32){
                velocities[warp][j]=rd(grid+10LL*r.id[j]+1);
                weights[warp][j]=r.a[j];
            }
            __syncwarp();
            V J{};
            int changed=0;
            if(!lane){
                V v{};
                for(int j=0;j<n;++j)v+=velocities[warp][j]*weights[warp][j];
                double vn=dot(v,r.normal);
                double jn=fmax(0.,r.jn+(-fmax(0.,r.gap)/dt-vn)/r.inv);
                if(jn!=0. || r.jn!=0. || r.jt.x!=0. || r.jt.y!=0. || r.jt.z!=0.){
                    V jt=r.jt-(v-r.normal*vn)*(1/r.inv);
                    double cap=mu*jn,l=norm(jt);if(l>cap)jt=jt*(cap/l);
                    J=r.normal*(jn-r.jn)+jt-r.jt;
                    changed=(jn!=r.jn || jt.x!=r.jt.x || jt.y!=r.jt.y || jt.z!=r.jt.z);
                    r.jn=jn;r.jt=jt;
                    if((J.x!=0. || J.y!=0. || J.z!=0.))
                        atomicAdd(work,dot(v,J)+.5*r.inv*dot(J,J));
                }
                bool moving=(J.x!=0. || J.y!=0. || J.z!=0.);
                if constexpr(sleep_rows)sleeping[row]=(!changed && !moving)?epoch+color:0;
                if((changed || moving) && touched)atomicExch(touched,1);
            }
            J.x=__shfl_sync(0xffffffff,J.x,0);J.y=__shfl_sync(0xffffffff,J.y,0);J.z=__shfl_sync(0xffffffff,J.z,0);
            if(J.x!=0. || J.y!=0. || J.z!=0.){
                for(int j=lane;j<n;j+=32){
                    double* p=grid+10LL*r.id[j];
                    wr(p+1,velocities[warp][j]+J*(weights[warp][j]/p[0]));
                    if constexpr(sleep_rows)stamps[r.id[j]]=epoch+color;
                }
            }
            __syncwarp();
        }
        if constexpr(cooperative){cg::this_grid().sync();}else{__syncthreads();}
    }
}
extern "C" int contact_idle_sweep(int colors,int blocks,const int* offsets,const int* order,PairState* rows,
                                  double* grid,double dt,double mu,double* work,int* touched){
    if(blocks==1){
        idle_sweep<false,false><<<1,256>>>(colors,offsets,order,rows,grid,dt,mu,work,touched,nullptr,nullptr,0);
        return cudaGetLastError();
    }
    int* nil=nullptr; int epoch=0;
    void *args[]={&colors,&offsets,&order,&rows,&grid,&dt,&mu,&work,&touched,&nil,&nil,&epoch};
    return cudaLaunchCooperativeKernel((void*)idle_sweep<true,false>,blocks,256,args);
}


extern "C" int contact_sleep_sweep(int colors,int blocks,const int* offsets,const int* order,PairState* rows,
        double* grid,double dt,double mu,double* work,int* touched,int* stamps,int* sleeping,int epoch){
    if(blocks==1){
        idle_sweep<false,true><<<1,256>>>(colors,offsets,order,rows,grid,dt,mu,work,touched,stamps,sleeping,epoch);
        return cudaGetLastError();
    }
    void *args[]={&colors,&offsets,&order,&rows,&grid,&dt,&mu,&work,&touched,&stamps,&sleeping,&epoch};
    return cudaLaunchCooperativeKernel((void*)idle_sweep<true,true>,blocks,256,args);
}
// Mark every possible wall receiver. This conservative wake-up includes rows with zero wall impulse.
__global__ void mark_wall_nodes(int n,const int* idx,int* stamp,int epoch){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && idx[i]>=0)atomicMax(stamp+idx[i],epoch);
}
extern "C" int contact_stamp_walls(int n,const int* idx,int* stamp,int epoch){
    if(n)mark_wall_nodes<<<(n+255)/256,256>>>(n,idx,stamp,epoch);
    return cudaGetLastError();
}
