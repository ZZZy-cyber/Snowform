// Deterministic greedy coloring on the conflict DAG. A row depends only on
// the immediately preceding writer of each of its 54 fields. Independent
// rows may execute on different SMs and still see exactly the serial prefix.
#include <cuda/atomic>
__global__ void parallel_color_rows(int rows,int words,const int* fields,const int* previous,
                                    unsigned long long* used,int* done,int* ticket,int* colors){
    int lane=threadIdx.x%32;
    for(;;){
        int row=lane==0?atomicAdd(ticket,1):0;
        row=__shfl_sync(0xffffffff,row,0);
        if(row>=rows)return;
        const long long i=54LL*row+lane;
        int a=fields[i],b=lane<22?fields[i+32]:-1;
        int pa=previous[i],pb=lane<22?previous[i+32]:-1;
        for(;;){
            bool ready=(pa<0 || cuda::atomic_ref<int,cuda::thread_scope_device>(done[pa]).load(cuda::memory_order_acquire)) &&
                       (pb<0 || cuda::atomic_ref<int,cuda::thread_scope_device>(done[pb]).load(cuda::memory_order_acquire));
            if(__all_sync(0xffffffff,ready))break;
            __nanosleep(64);
        }
        int color=-1;
        for(int w=0;w<words;++w){
            auto bits=(a<0?0ULL:used[(long long)a*words+w])|
                      (b<0?0ULL:used[(long long)b*words+w]);
            for(int shift=16;shift;shift/=2)bits|=__shfl_xor_sync(0xffffffff,bits,shift);
            if(~bits){
                color=64*w+__ffsll(~bits)-1;
                const auto bit=1ULL<<(color%64);
                if(a>=0)atomicOr(used+(long long)a*words+w,bit);
                if(b>=0)atomicOr(used+(long long)b*words+w,bit);
                break;
            }
        }
        __threadfence();
        __syncwarp();
        if(!lane){
            colors[row]=color;
            cuda::atomic_ref<int,cuda::thread_scope_device>(done[row]).store(1,cuda::memory_order_release);
        }
    }
}
extern "C" int parallel_color_gpu(int rows,int words,int blocks,const int* fields,const int* prev,
                                   unsigned long long* used,int* done,int* ticket,int* colors){
    parallel_color_rows<<<blocks,128>>>(rows,words,fields,prev,used,done,ticket,colors);
    return cudaGetLastError();
}

