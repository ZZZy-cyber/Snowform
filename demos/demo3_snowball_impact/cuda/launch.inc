#ifdef __CUDACC__
static cudaStream_t stream;
static cudaGraphExec_t cached=nullptr;
static S last{};static double lastDt=0;static int lastTail=-1;
#define RUN(f,count,...) f<<<((count)+127)/128,128,0,stream>>>(s,##__VA_ARGS__)
#else
#define RUN(f,count,...) do{for(current=0;current<(count);++current)f(s,##__VA_ARGS__);}while(0)
#endif
void groups(S s){
 RUN(resetGroups,s.n);if(s.nb){RUN(unionBonds,s.n);}RUN(compress,s.n);
}
void block(S s,double dt,int n,int tail){
 if(tail){groups(s);RUN(lists,s.n,0);RUN(air,s.n,n*dt);RUN(addAir,s.n);}
 for(int k=0;k<n;k++){
  RUN(refreshBondRows,s.n);
  if(tail){
   RUN(rollWall,s.n,dt);RUN(clearRollMasks,s.n);RUN(markRollPairs,s.n);RUN(seedRollWave,s.n);
   // Bound launch overhead. Any longer dependency path is drained in the exact original order.
   constexpr int waves=48;
   for(int phase=0;phase<waves;++phase){RUN(rollWave,s.n,dt,phase&1);}
   RUN(finishRollWave,s.n,dt,waves&1);
  }
  if(s.nb){RUN(bondStep,s.n,dt);}
  RUN(clearBins,s.bins);RUN(bins,s.n);RUN(candidates,s.n);
  if(tail){RUN(indexPeers,s.n,0);}
  RUN(resetSearch,1);
  RUN(forces,s.n,dt);RUN(surfaces,s.n,dt);RUN(integrate,s.n,dt,tail);RUN(tick,1,dt);
 }
}
extern "C" int sf_advance_gpu(S* state,double dt,int steps,int tail){
 S s=*state;
#ifdef __CUDACC__
 cudaError_t err=cudaSuccess;
 if(!stream && (err=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return err;
 if(tail){RUN(indexPeers,s.n,1);}
 if(steps>=32 && (memcmp(&last,&s,sizeof(S))!=0 || lastDt!=dt || lastTail!=tail || !cached)){
  if(cached){if((err=cudaGraphExecDestroy(cached)))return err;cached=nullptr;}
  if((err=cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)))return err;
  block(s,dt,32,tail);
  cudaGraph_t g;
  if((err=cudaStreamEndCapture(stream,&g)))return err;
  err=cudaGraphInstantiate(&cached,g,0);cudaGraphDestroy(g);if(err)return err;
  last=s;lastDt=dt;lastTail=tail;
 }
 for(;steps>=32;steps-=32)if((err=cudaGraphLaunch(cached,stream)))return err;
#else
 if(tail){RUN(indexPeers,s.n,1);}
 for(;steps>=32;steps-=32)block(s,dt,32,tail);
#endif
 if(steps)block(s,dt,steps,tail);
 RUN(updateVolume,s.n);groups(s);
#ifdef __CUDACC__
 if((err=cudaGetLastError()))return err;
 return cudaStreamSynchronize(stream);
#else
 return 0;
#endif
}


extern "C" int sf_release(){
#ifdef __CUDACC__
 if(cached){auto err=cudaGraphExecDestroy(cached);if(err)return err;cached=nullptr;}
 if(stream){auto err=cudaStreamDestroy(stream);if(err)return err;stream=nullptr;}
#endif
 return 0;
}
