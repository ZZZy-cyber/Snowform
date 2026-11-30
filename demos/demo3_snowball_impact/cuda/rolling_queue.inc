// Local incident queues preserve the original order of all impulses that share a particle.
// A row's owned contacts come first in the original cell order, then later owners by ID.
constexpr int maskWords = (capacity + 31) / 32;
static_assert(capacity == 96, "keep mask and device allocation in sync");

KERNEL void indexPeers(S s, int force) {
 INDEX(i,s.n);
 if(!force && !s.ctrl[0])return;
 for(int k=0;k<s.count[i];++k){
  const int j=s.near[i*capacity+k];
  if(j>=i)continue;
  int m=0;
  while(m<s.count[j] && s.near[j*capacity+m]!=i)++m;
  if(m==s.count[j]){
   atomicExch(s.ctrl+1,1);
   s.peerSlot[i*capacity+k]=255;
   continue;
  }
  s.peerSlot[i*capacity+k]=static_cast<unsigned char>(m);
  s.peerSlot[j*capacity+m]=static_cast<unsigned char>(k);
 }
}

KERNEL void clearRollMasks(S s){
 INDEX(i,s.n);
 s.front0[i]=s.front1[i]=-1;
 for(int w=0;w<maskWords;++w)s.rollMasks[i*maskWords+w]=0;
}

FN void markEndpoint(S s,int i,int k){
 unsigned int* word=s.rollMasks+i*maskWords+k/32;
 unsigned int bit=1u<<(k%32);
#ifdef __CUDACC__
 atomicOr(word,bit);
#else
 *word |= bit;
#endif
}

KERNEL void markRollPairs(S s){
 INDEX(i,s.n);
 for(int k=0;k<s.count[i];++k){
  const int e=i*capacity+k,j=s.near[e];
  if(j>i)break;
  V n;double fn;
  if(!rollPair(s,i,j,n,fn))continue;
  const int m=s.peerSlot[e];
  if(m>=capacity)continue; // indexPeers has already reported a broken neighbour list.
  s.arrivals[e]=0;
  markEndpoint(s,i,k);
  markEndpoint(s,j,m);
 }
}

// Return the first active canonical edge after this cursor in a vertex's queue.
FN int nextRoll(S s,int i,int start){
 for(int word=start/32;word<maskWords;++word){
  unsigned int bits=s.rollMasks[i*maskWords+word];
  if(word==start/32)bits &= (~0u << (start%32));
  if(!bits)continue;
#ifdef __CUDACC__
  const int k=word*32+__ffs(bits)-1;
#else
  const int k=word*32+__builtin_ctz(bits);
#endif
  const int slot=i*capacity+k,other=s.near[slot];
  return other<i ? slot : other*capacity+s.peerSlot[slot];
 }
 return -1;
}

// The second arrival owns the edge. Release/acquire transfers both endpoints' spin
// and rolling ledger across workers, including when successors run in different blocks.
FN bool claimRoll(S s,int e){
 if(e<0)return false;
#ifdef __CUDACC__
 cuda::atomic_ref<int,cuda::thread_scope_device> arrivals(s.arrivals[e]);
 return arrivals.fetch_add(1,cuda::memory_order_acq_rel)==1;
#else
 return s.arrivals[e]++==1;
#endif
}

// A ready edge exclusively owns both endpoints. Ready edges form a matching,
// so one output slot per owner is sufficient; a later wave consumes it.
FN void publishRoll(S s,int* out,int e){
 if(claimRoll(s,e))out[e/capacity]=e;
}
KERNEL void seedRollWave(S s){
 INDEX(i,s.n);
 publishRoll(s,s.front0,nextRoll(s,i,0));
}
FN void consumeRoll(S s,double dt,int e,int& left,int& right){
  const int i=e/capacity,k=e%capacity,j=s.near[e];
  V d=s.x[i]-s.x[j];const double l=sqrt(dot(d,d));V n=d*(1./l);
  const double fn=normalForce(s,j,i,n,(s.r[i]+s.r[j])-l);
  V rel=s.w[i]-s.w[j];double a=inertia(s,i),b=inertia(s,j),ir=a*b/(a+b);
  V impulse=rollImpulse(rel,n,fn,minimum(s.r[i],s.r[j]),ir,dt);
  s.log[i].rollLoss+=dot(impulse,rel)-.5*dot(impulse,impulse)/ir;
  s.w[j]+=impulse*(1./b);s.w[i]-=impulse*(1./a);
  left=nextRoll(s,i,k+1);
  right=nextRoll(s,j,s.peerSlot[e]+1);
}
KERNEL void rollWave(S s,double dt,int phase){
 INDEX(i,s.n);
 int* in=phase?s.front1:s.front0;
 int* out=phase?s.front0:s.front1;
 const int e=in[i];
 if(e<0)return;
 in[i]=-1;
 int left,right;
 consumeRoll(s,dt,e,left,right);
 publishRoll(s,out,left);
 publishRoll(s,out,right);
}
KERNEL void finishRollWave(S s,double dt,int phase){
 INDEX(seed,s.n);
 int e=(phase?s.front1:s.front0)[seed];
 if(e<0)return;
 int deferred=-1;
 for(;;){
  int left,right;
  consumeRoll(s,dt,e,left,right);
  const bool takeLeft=claimRoll(s,left),takeRight=claimRoll(s,right);
  if(takeLeft){
   // Both arrivals were consumed. This ready edge is now private to this worker,
   // so its counter can hold a stack link. Other workers never wait or spin.
   if(takeRight){s.arrivals[right]=deferred;deferred=right;}
   e=left;
  }else if(takeRight)e=right;
  else if(deferred>=0){e=deferred;deferred=s.arrivals[e];}
  else return;
 }
}
