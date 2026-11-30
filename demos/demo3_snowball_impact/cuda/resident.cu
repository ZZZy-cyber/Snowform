// Resident cohesive DEM. Compile as CUDA for production or ordinary C++ for the local parity harness.
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda/atomic>
#define FN __device__ inline
#define KERNEL __global__
#define INDEX(i,n) const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return
#else
#define FN inline
#define KERNEL
static thread_local int current;
#define INDEX(i,n) const int i=current;if(i>=n)return
inline int atomicCAS(int* p,int a,int b){int old=*p;if(old==a)*p=b;return old;}
inline int atomicExch(int* p,int b){int old=*p;*p=b;return old;}
inline void __threadfence(){}
#endif
template<class T> FN T minimum(T a,T b){return a<b?a:b;}
template<class T> FN T maximum(T a,T b){return a>b?a:b;}
FN double clip(double x,double lo,double hi){return minimum(maximum(x,lo),hi);}
#include "scalar.inc"
constexpr int capacity=96;
struct Cell{int x,y,z;};
struct Quaternion{V u;double w;};
struct BondLog{double fracture,plastic,visc,elastic,first;};
struct Log{
 V wall,ground,air;
 double airWork,rollLoss,visc,fric,contactE,firstWall,firstGround,peakDepth,snowImpulse;
};
struct S{
 int n,nb,bins;double cell,areaRatio;
 V lo,hi;
 double q[12],card[4];
 V *x,*v,*w,*force,*torque,*bondForce,*bondTorque,*ref,*groupP;
 double *m,*r,*volume,*diam,*groupM,*groupV,*time;
 int *row,*adj,*head,*next,*near,*count,*ctrl,*root,*first,*link,*rolling,*groupN;
 int *activeAdj,*ownedAdj,*activeEnd,*ownedEnd,*bondRowsReady;
 Cell* cellId; B* bonds;Patch* patches;Interface* adhesive;Log* log;BondLog* bl;Quaternion* quat;
 unsigned char* peerSlot;unsigned int* rollMasks;int* arrivals;int* front0;int* front1;
};
extern "C" int sf_bytes(int i){
 int sizes[]={sizeof(S),sizeof(B),sizeof(Patch),sizeof(Interface),sizeof(Log),sizeof(BondLog),sizeof(Quaternion)};
 return sizes[i];
}
FN int hashCell(Cell a,int mask){
 return ((unsigned(a.x)*73856093u)^(unsigned(a.y)*19349663u)^(unsigned(a.z)*83492791u)) & mask;
}
KERNEL void clearBins(S s){INDEX(i,s.bins);if(s.ctrl[0])s.head[i]=-1;}
KERNEL void bins(S s){
 INDEX(i,s.n);if(!s.ctrl[0])return;
 V p=s.x[i];Cell a={(int)floor(p.x/s.cell),(int)floor(p.y/s.cell),(int)floor(p.z/s.cell)};
 s.cellId[i]=a;s.next[i]=atomicExch(&s.head[hashCell(a,s.bins-1)],i);s.ref[i]=p;
}
KERNEL void candidates(S s){
 INDEX(i,s.n);if(!s.ctrl[0])return;
 Cell a=s.cellId[i];int* ids=s.near+i*capacity;int count=0;
 for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){
  Cell b={a.x+dx,a.y+dy,a.z+dz};int old=count;
  for(int j=s.head[hashCell(b,s.bins-1)];j>=0;j=s.next[j]){
   Cell c=s.cellId[j];if(i==j || c.x!=b.x || c.y!=b.y || c.z!=b.z)continue;
   V d=s.x[j]-s.x[i];double reach=s.r[i]+s.r[j]+.45*s.q[0];
   if(dot(d,d)>=reach*reach)continue;
   if(count>=capacity){atomicExch(s.ctrl+1,1);return;}
   int k=count++;while(k>old && ids[k-1]>j){ids[k]=ids[k-1];--k;}ids[k]=j;
  }
 }
 // Legacy scatter visits pairs owned by i first (cell order), then later owners in ascending ID.
 int ordered[capacity],used=0;
 for(int k=0;k<count;k++)if(ids[k]<i)ordered[used++]=ids[k];
 int split=used;
 for(int k=0;k<count;k++)if(ids[k]>i){int j=used++;while(j>split && ordered[j-1]>ids[k]){
     ordered[j]=ordered[j-1];--j;}ordered[j]=ids[k];}
 for(int k=0;k<count;k++)ids[k]=ordered[k];
 s.count[i]=count;
}
// One row per particle, in the original force summation order. The owned subset
// evaluates each bond exactly once. Derived rows can be rebuilt after a restart.
KERNEL void refreshBondRows(S s){
 INDEX(i,s.n);
 if(!s.ctrl[0] && *s.bondRowsReady)return;
 // On restore the neighbour search may still be valid. Use its saved origins
 // so that the same displacement proof holds until the next search rebuild.
 const V* origin=s.ctrl[0] ? s.x : s.ref;
 const double skin=.45*s.q[0];
 int active=s.row[i],owned=active;
 for(int k=s.row[i];k<s.row[i+1];++k){
  const int e=s.adj[k];const B& b=s.bonds[e];
  if(b.damage>=1.){
   const V d=origin[b.a]-origin[b.b];
   const double reach=b.L*(1.+b.plastic)+skin;
   if(dot(d,d)>reach*reach){
    // The original dense early exit cleared these instantaneous values.
    // Cumulative fracture, dissipation, and material history remain intact.
    if(b.a==i){s.bondForce[e]=s.bondTorque[e]=V{};s.bl[e].elastic=0.;}
    continue;
   }
  }
  s.activeAdj[active++]=e;
  if(b.a==i)s.ownedAdj[owned++]=e;
 }
 s.activeEnd[i]=active;s.ownedEnd[i]=owned;
}
KERNEL void resetSearch(S s){INDEX(i,1);s.ctrl[0]=0;*s.bondRowsReady=1;}
FN int root(int* parents,int i){while(parents[i]!=i)i=parents[i];return i;}
FN void unite(int* p,int i,int j){
 for(;;){
  int a=root(p,i),b=root(p,j);if(a==b)return;
  int hi=maximum(a,b),lo=minimum(a,b);
  if(atomicCAS(p+hi,hi,lo)==hi)return;
 }
}
KERNEL void resetGroups(S s){INDEX(i,s.n);s.root[i]=i;s.first[i]=-1;s.link[i]=-1;s.rolling[i]=0;}
KERNEL void unionBonds(S s){
 INDEX(i,s.n);
 // On the first call (including restart) the derived rows may not exist yet.
 const bool ready=*s.bondRowsReady!=0;
 const int end=ready ? s.ownedEnd[i] : s.row[i+1];
 const int* edges=ready ? s.ownedAdj : s.adj;
 for(int k=s.row[i];k<end;++k){
  const B& b=s.bonds[edges[k]];
  if(b.a==i && b.damage<1.)unite(s.root,b.a,b.b);
 }
}
KERNEL void compress(S s){INDEX(i,s.n);s.root[i]=root(s.root,i);}
FN void insert(int* head,int* next,int id){
 // Sorted lists give the same group reduction order after restart.
 int* cursor=head;
 for(;;){
  int old=atomicCAS(cursor,-1,-1);
  if(old>=0 && old<id){cursor=next+old;continue;}
  next[id]=old;__threadfence();
  if(atomicCAS(cursor,old,id)==old)return;
 }
}
KERNEL void lists(S s,int roll){INDEX(i,s.n);if(!roll || s.rolling[i])insert(s.first+s.root[i],s.link,i);}
KERNEL void air(S s,double dt){
 INDEX(i,s.n);if(s.first[i]<0)return;
 V mom{};double m=0,volume=0;int count=0;
 for(int j=s.first[i];j>=0;j=s.link[j]){m+=s.m[j];volume+=s.volume[j];mom+=s.v[j]*s.m[j];++count;}
 double dia=cbrt(6*volume/3.141592653589793),am=3.141592653589793*dia*dia/(4*m);
 if(count==1){dia=s.diam[i]*sqrt(s.areaRatio);am=1.5*s.areaRatio/(917*s.diam[i]);}
 V u=mom*(1./m);double speed=mag(u),Re=1.27*speed*dia/1.70e-5;
 double cd=Re<1000 ? (24*1.70e-5/(1.27*dia))*(1+.15*pow(Re,.687)):.44*speed;
 V dv=u*expm1(-dt*.5*1.27*am*cd);
 s.groupP[i]=dv;s.log[i].air+=dv*m;s.log[i].airWork+=m*(dot(u,dv)+.5*dot(dv,dv));
}
KERNEL void addAir(S s){INDEX(i,s.n);s.v[i]+=s.groupP[s.root[i]];}
FN double inertia(S s,int i){return .4*s.m[i]*s.r[i]*s.r[i];}
KERNEL void rollWall(S s,double dt){
 INDEX(i,s.n);double I=inertia(s,i);
 for(int p=0;p<2;p++){
  V n;double dist;if(!planeContact(s.lo,s.hi,p,s.x[i],s.r[i],n,dist))continue;
  double k=1.8*s.m[i]*1.e6/(220*s.q[0]*s.q[0]);
  double fn=maximum(0.,k*(s.r[i]-dist)-2*s.q[7]*sqrt(k*s.m[i])*dot(s.v[i],n));
  V j=rollImpulse(s.w[i],n,fn,s.r[i],I,dt);s.log[i].rollLoss+=dot(j,s.w[i])-.5*dot(j,j)/I;
  s.w[i]-=j*(1./I);
 }
}
FN bool bonded(S s,int i,int j){
 for(int k=s.row[i];k<s.activeEnd[i];++k){B& b=s.bonds[s.activeAdj[k]];if((b.a==j||b.b==j)&&b.damage<1)return true;}return false;
}
FN double normalForce(S s,int i,int j,V n,double depth){
 double k=.48*(s.m[i]+s.m[j])*1.e6/(220*s.q[0]*s.q[0]);
 double mass=s.m[i]*s.m[j]/(s.m[i]+s.m[j]);
 return maximum(0.,k*depth-2*s.q[9]*sqrt(k*mass)*dot(s.v[j]-s.v[i],n));
}
FN bool rollPair(S s,int i,int j,V& n,double& fn){
 if(j>=i)return false;
 V d=s.x[i]-s.x[j];double l2=dot(d,d),reach=s.r[i]+s.r[j];
 if(l2>=reach*reach || l2<1e-20 || bonded(s,i,j))return false;
 double l=sqrt(l2);n=d*(1./l);fn=normalForce(s,j,i,n,reach-l);return fn>0;
}
#include "rolling_queue.inc"
FN void evaluateBond(S s,int e,double dt){
 auto *x=s.x,*v=s.v,*w=s.w;auto m=s.m;
 auto bondForce=s.bondForce,bondTorque=s.bondTorque;B& b=s.bonds[e];
 auto &lgr=s.bl[e];double &plasticWork=lgr.plastic,&visc=lgr.visc,&E=lgr.elastic,&fracture=lgr.fracture,&firstBreak=lgr.first;
 double clock=*s.time,ks=s.q[1],cap0=s.q[2],capH=s.q[3],maxplastic=s.q[4],gamma=s.q[8],initialAlpha=s.q[11];int brokenCount=0;
 E=0;bondForce[e]=bondTorque[e]=V{};
 #include "bond.inc"
}
KERNEL void bondStep(S s,double dt){
 INDEX(i,s.n);
 for(int k=s.row[i];k<s.ownedEnd[i];++k)evaluateBond(s,s.ownedAdj[k],dt);
}
KERNEL void forces(S s,double dt){
 INDEX(i,s.n);V force={0,0,-s.q[10]*s.m[i]},torque{};
 for(int k=s.row[i];k<s.activeEnd[i];k++){int e=s.activeAdj[k];force+=s.bondForce[e]*(s.bonds[e].a==i?1.:-1.);torque+=s.bondTorque[e];}
 Log &log=s.log[i];log.contactE=0;
 for(int k=0;k<s.count[i];k++){
  int j=s.near[i*capacity+k];V dx=s.x[j]-s.x[i];double l=mag(dx),dep=s.r[i]+s.r[j]-l;
  if(dep<=0)continue;
  V n=dx*(1./l);V rel=s.v[j]-s.v[i]-cross(s.w[j]+s.w[i],n)*(.5*l);double vn=dot(rel,n);
  double mass=s.m[i]*s.m[j]/(s.m[i]+s.m[j]),stiff=.48*(s.m[i]+s.m[j])*1.e6/(220*s.q[0]*s.q[0]);
  double fn=maximum(0.,stiff*dep-2*s.q[9]*sqrt(stiff*mass)*vn);
  V vt=rel-n*vn;double ut=mag(vt),ft=minimum(s.q[5]*fn,.25*mass*ut/dt);
  V f=n*(-fn)+vt*(ft/maximum(ut,1e-12));force+=f;torque+=cross(n,f)*(.5*l);
  if(i<j){log.snowImpulse+=fn*dt;log.visc+=maximum(0.,(stiff*dep-fn)*vn*dt);log.fric+=ft*ut*dt;log.contactE+=.5*stiff*dep*dep;}
 }
 s.force[i]=force;s.torque[i]=torque;
}
KERNEL void surfaces(S s,double dt){
 INDEX(i,s.n);auto *x=s.x,*w=s.w,*v=s.v,*force=s.force,*torque=s.torque;
 auto *m=s.m,*r=s.r;V lo=s.lo,hi=s.hi;double clock=*s.time;
 double h=s.q[0],muW=s.q[6],gammaW=s.q[7];
 Interface &interface=s.adhesive[i];interface.peakPa=s.card[0];interface.onset=s.card[1];interface.release=s.card[2];interface.preloadPa=s.card[3];interface.storage=0;
 Patch* patches=s.patches;Log &l=s.log[i];double &visc=l.visc,&fric=l.fric,&contactE=l.contactE,&penetration=l.peakDepth,&firstWall=l.firstWall;
 double &wallX=l.wall.x,&wallY=l.wall.y,&wallZ=l.wall.z,&floorX=l.ground.x,&floorY=l.ground.y,&floorZ=l.ground.z;
 double reaction=0,wContact=0;
 for(int plane=0;plane<2;plane++){
 #include "wall.inc"
 if(plane && fn>0 && l.firstGround<0)l.firstGround=clock;
 }
}
KERNEL void integrate(S s,double dt,int tail){
 INDEX(i,s.n);s.v[i]+=s.force[i]*(dt/s.m[i]);s.w[i]+=s.torque[i]*(dt/inertia(s,i));s.x[i]+=s.v[i]*dt;
 if(tail){auto& q=s.quat[i];V r=s.w[i]*(.5*dt),u=q.u+r*q.w+cross(r,q.u);q.w-=dot(r,q.u);double inv=1./sqrt(dot(u,u)+q.w*q.w);q.u=u*inv;q.w*=inv;}
 V d=s.x[i]-s.ref[i];if(dot(d,d)>(.21*s.q[0])*(.21*s.q[0]))atomicExch(s.ctrl,1);
}
KERNEL void tick(S s,double dt){INDEX(i,1);*s.time+=dt;}
KERNEL void updateVolume(S s){INDEX(i,s.n);double A=0,plastic=0;
 for(int k=s.row[i];k<s.row[i+1];k++){B &b=s.bonds[s.adj[k]];A+=b.A;plastic+=b.A*b.plastic;}
 s.volume[i]=s.m[i]/220.*exp(A?3*plastic/A:0.);
}

#include "launch.inc"
#include "flight.inc"
