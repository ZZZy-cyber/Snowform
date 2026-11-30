// Process 64 first-fit colors at a time. A postponed row cannot affect any
// choice within this band. Retain its input order for the next band.
__global__ void color_band_kernel(int rows,const int* selected,const int* support,
                                  unsigned long long* used,int* colors,int first) {
    int lane=threadIdx.x;
    for(int i=0;i<rows;++i){
        int row=selected?selected[i]:i;
        int a=support[54LL*row+lane];
        int b=lane+32<54?support[54LL*row+lane+32]:-1;
        unsigned long long bits=(a<0?0:used[a])|(b<0?0:used[b]);
        for(int shift=16;shift;shift/=2) bits|=__shfl_xor_sync(0xffffffff,bits,shift);
        if(~bits){
            int j=__ffsll(~bits)-1;
            if(!lane)colors[row]=first+j;
            // Writes to duplicate IDs must be atomic even within the same warp.
            unsigned long long bit=1ULL<<j;
            if(a>=0)atomicOr(used+a,bit);
            if(b>=0)atomicOr(used+b,bit);
        }
        __syncwarp();
    }
}
extern "C" int color_band_gpu(int rows,const int* selected,const int* fields,
                              unsigned long long* used,int* colors,int first){
    color_band_kernel<<<1,32>>>(rows,selected,fields,used,colors,first);return cudaGetLastError();
}

#include <cooperative_groups.h>
namespace sf_contact_cg=cooperative_groups;
constexpr int contact_warps=8;
struct GatherContact { V velocity; double a; };
template<bool multiple>
__global__ void fused_pair_sweep(int groups,const int *offset,const int* order,PairRow *rows,
                                 double* grid,double dt,double mu,double* work) {
    __shared__ GatherContact scratch[contact_warps][54];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int worker=blockIdx.x*contact_warps+warp, stride=gridDim.x*contact_warps;
    for(int color=0;color<groups;++color){
        for(int idx=offset[color]+worker;idx<offset[color+1];idx+=stride){
            PairRow &r=rows[order[idx]];
            if(r.inv<=1.e-12)continue;
            for(int j=lane;j<r.n;j+=32){
                scratch[warp][j]={rd(grid+10LL*r.id[j]+1),r.a[j]};
            }
            __syncwarp();V J{};
            if(!lane){
                V v{};
                // Same accumulation order and contact law as pair_project_kernel.
                for(int j=0;j<r.n;++j)v+=scratch[warp][j].velocity*scratch[warp][j].a;
                double vn=dot(v,r.nrm),jn=fmax(0.,r.jn+(-fmax(0.,r.gap)/dt-vn)/r.inv);
                V jt=r.jt-(v-r.nrm*vn)*(1/r.inv);double cap=mu*jn,l=norm(jt);if(l>cap)jt=jt*(cap/l);
                J=r.nrm*(jn-r.jn)+jt-r.jt;r.jn=jn;r.jt=jt;
                atomicAdd(work,dot(v,J)+.5*r.inv*dot(J,J));
            }
            J.x=__shfl_sync(0xffffffff,J.x,0);J.y=__shfl_sync(0xffffffff,J.y,0);J.z=__shfl_sync(0xffffffff,J.z,0);
            for(int j=lane;j<r.n;j+=32){
                double *p=grid+10LL*r.id[j];
                wr(p+1,scratch[warp][j].velocity+J*(scratch[warp][j].a/p[0]));
            }
            __syncwarp();
        }
        if constexpr(multiple){sf_contact_cg::this_grid().sync();}else{__syncthreads();}
    }
}
extern "C" int fused_pair_gpu(int groups,int blocks,const int* offset,const int *order,
                               PairRow* rows,double* grid,double dt,double mu,double* work) {
    if(blocks==1){
        fused_pair_sweep<false><<<1,32*contact_warps>>>(groups,offset,order,rows,grid,dt,mu,work);
        return cudaGetLastError();
    }
    void *args[]={&groups,&offset,&order,&rows,&grid,&dt,&mu,&work};
    return cudaLaunchCooperativeKernel((void*)fused_pair_sweep<true>,blocks,32*contact_warps,args);
}

