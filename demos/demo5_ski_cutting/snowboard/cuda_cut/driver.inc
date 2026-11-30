// Launch the same per-lane operations in the host parity harness and in CUDA.
// The production entry point instantiates CUDA only.
enum Stage { ClearOld, ResetStep, SampleWake, WakeBed, ResetForces, Bonds, Scatter, GridUpdate, Gather, Commit };
template<Stage S>
HD void stage(Engine& e,const Pose* pair,double dt,int lane,int stride){
    if constexpr(S==ClearOld){
        e.clearCeiling(lane,stride);
        for(int j=lane;j<e.activeNodes.n;j+=stride){
            int i=e.activeNodes[j];e.grid[i]=Node{};e.keys[i]=-1;
        }
    }else if constexpr(S==ResetStep){
        if(lane==0)e.resetStep();
    }else if constexpr(S==SampleWake){
        for(int k=lane;k<e.wakeSamples.n;k+=stride)e.sampleWake(k,pair[1]);
    }else if constexpr(S==WakeBed){
        if(lane==0)e.beginStep(pair[1]);
    }else if constexpr(S==ResetForces){
        for(int i=lane;i<e.x.n;i+=stride){e.body[i]={};e.torque[i]={};}
    }else if constexpr(S==Bonds){
        for(int j=lane;j<e.bonds.n;j+=stride)e.bondStep(j,dt);
    }else if constexpr(S==Scatter){
        for(int i=lane;i<e.x.n;i+=stride)e.forces(i,dt);
    }else if constexpr(S==GridUpdate){
        for(int j=lane;j<e.activeNodes.n;j+=stride){
            Node& g=e.grid[e.activeNodes[j]];
            if(g.mass<1.e-10)continue;
            g.old=g.mom*(1/g.mass);g.mom=g.old+g.force*(dt/g.mass)+V{0,0,-9.81*dt};
        }
    }else if constexpr(S==Gather){
        for(int i=lane;i<e.x.n;i+=stride)e.integrate(i,pair[0],pair[1],dt);
    }else if(lane==0)e.finishStep(dt);
}

inline void prepare(Engine& e){
    int capacity=65536;
    while(capacity<e.x.n+32768)capacity*=2;
    for(auto* buf:{&e.x,&e.v,&e.w,&e.rest,&e.body,&e.torque})buf->reserve(capacity);
    e.particles.reserve(capacity);e.m.reserve(capacity);e.birthSteps.reserve(capacity);
    e.landing.reserve(capacity);e.wakeCandidates.resize(e.wakeSamples.n);
    // At most six incident axis-neighbour bonds per new source.
    int bonds=e.bonds.n+6*(capacity-e.x.n);
    e.bonds.reserve(bonds);e.bondForce.reserve(bonds);e.bondTorque.reserve(bonds);
    e.ceilingCells.reserve(e.nx*e.ny);e.supportCells.reserve(e.nx*e.ny);
    // Eight nonzero stencil nodes per active point at worst. Reserve a second
    // slot per key so linear probing always terminates, even at peak loading.
    int slots=16*capacity;
    if(slots>e.keys.size()){
        e.activeNodes.clear();e.activeNodes.reserve(8*capacity);
        e.keys.resize(slots);std::fill(e.keys.begin(),e.keys.end(),-1LL);
        e.grid.resize(slots);std::fill(e.grid.begin(),e.grid.end(),Node{});
    }
}

#ifdef __CUDACC__
template<Stage S> __global__ void runStage(Engine* e,const Pose* poses,double dt,int* index){
    stage<S>(*e,poses+*index,dt,blockIdx.x*blockDim.x+threadIdx.x,gridDim.x*blockDim.x);
    if constexpr(S==Commit){if(threadIdx.x==0 && blockIdx.x==0)++*index;}
}
struct Batch {
    Pose* poses=nullptr;int* index=nullptr;
    cudaGraphExec_t graph=nullptr;cudaStream_t stream=nullptr;
    int capacity=0;double timestep=0;
    ~Batch(){
        if(graph)cudaGraphExecDestroy(graph);
        if(stream)cudaStreamDestroy(stream);
        if(poses)cudaFree(poses);
        if(index)cudaFree(index);
    }
    void configure(Engine* e,int count,double dt){
        if(graph && capacity>=count+1 && timestep==dt)return;
        if(graph){checked(cudaGraphExecDestroy(graph));graph=nullptr;}
        if(!stream)checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        if(!index)checked(cudaMalloc(&index,sizeof(int)));
        if(capacity<count+1){
            if(poses){checked(cudaFree(poses));poses=nullptr;}
            checked(cudaMalloc(&poses,(count+1)*sizeof(Pose)));capacity=count+1;
        }
        int device;cudaDeviceProp info{};
        checked(cudaGetDevice(&device));checked(cudaGetDeviceProperties(&info,device));
        int blocks=info.multiProcessorCount*4;
        checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        runStage<ClearOld><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<ResetStep><<<1,1,0,stream>>>(e,poses,dt,index);
        runStage<SampleWake><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<WakeBed><<<1,1,0,stream>>>(e,poses,dt,index);
        runStage<ResetForces><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<Bonds><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<Scatter><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<GridUpdate><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<Gather><<<blocks,128,0,stream>>>(e,poses,dt,index);
        runStage<Commit><<<1,1,0,stream>>>(e,poses,dt,index);
        cudaGraph_t captured=nullptr;
        checked(cudaStreamEndCapture(stream,&captured));
        auto status=cudaGraphInstantiateWithFlags(&graph,captured,0);
        cudaGraphDestroy(captured);checked(status);timestep=dt;
    }
};
#endif
#include "snapshot.inc"
struct Run : Engine {
    Snapshot snapshot;
    using Engine::Engine;
#ifdef __CUDACC__
    Batch batch;
#endif
    static void* operator new(size_t n){return allocate_bytes(n);}
    static void operator delete(void* p){release_bytes(p);}
};
static Snapshot& capture(Engine* e){
    auto& out=static_cast<Run*>(e)->snapshot;
    if(out.step==e->step)return out;
    const int n=e->particles.n, cells=e->nx*e->ny;
    out.values.reserve(e->particles.capacity*DoubleColumns);
    out.labels.reserve(e->particles.capacity*IntColumns);out.flags.reserve(e->particles.capacity*2);
    out.values.resize(n*DoubleColumns);out.labels.resize(n*IntColumns);out.flags.resize(2*n);
    out.bed.resize(3*cells);
#ifdef __CUDACC__
    auto values=out.values.ptr;auto labels=out.labels.ptr;auto flags=out.flags.ptr;auto bed=out.bed.ptr;
    if(n)particlesToCache<<<(n+255)/256,256>>>(e,values,labels,flags,n);
    bedToCache<<<(cells+255)/256,256>>>(e,bed,cells);
    checked(cudaDeviceSynchronize());
#else
    for(int i=0;i<n;i++)cacheParticle(*e,out.values.ptr,out.labels.ptr,out.flags.ptr,i,n);
    for(int i=0;i<cells;i++)cacheBed(*e,out.bed.ptr,i,cells);
#endif
    out.step=e->step;return out;
}
static thread_local std::string lastError;
extern "C" int capture_checked(Engine* e){
    try{capture(e);return 0;}
    catch(const std::exception& ex){lastError=ex.what();return -1;}
}
extern "C" const char* cut_error(){return lastError.c_str();}
extern "C" int advance_checked(Engine* engine,const Pose* poses,int count,double dt){
    try {
        auto& e=*static_cast<Run*>(engine);prepare(e);
#ifdef __CUDACC__
        auto& b=e.batch;b.configure(&e,count,dt);
        // Keep launch handles local; on basic managed-memory systems the host
        // must not touch Run metadata while any GPU work is outstanding.
        auto stream=b.stream;auto graph=b.graph;auto devicePoses=b.poses;auto index=b.index;
        checked(cudaMemcpyAsync(devicePoses,poses,(count+1)*sizeof(Pose),cudaMemcpyHostToDevice,stream));
        checked(cudaMemsetAsync(index,0,sizeof(int),stream));
        for(int k=0;k<count;++k)checked(cudaGraphLaunch(graph,stream));
        checked(cudaStreamSynchronize(stream));
#else
        for(int k=0;k<count;++k){
            stage<ClearOld>(e,poses+k,dt,0,1);stage<ResetStep>(e,poses+k,dt,0,1);
            stage<SampleWake>(e,poses+k,dt,0,1);stage<WakeBed>(e,poses+k,dt,0,1);
            stage<ResetForces>(e,poses+k,dt,0,1);stage<Bonds>(e,poses+k,dt,0,1);
            stage<Scatter>(e,poses+k,dt,0,1);stage<GridUpdate>(e,poses+k,dt,0,1);
            stage<Gather>(e,poses+k,dt,0,1);stage<Commit>(e,poses+k,dt,0,1);
        }
#endif
        return 0;
    }catch(const std::exception& ex){lastError=ex.what();return -1;}
}
