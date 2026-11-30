#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
using std::sqrt;
struct V { double x,y,z; };
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,double k){return {a.x*k,a.y*k,a.z*k};}
inline void operator+=(V& a,V b){a=a+b;}
inline void operator-=(V& a,V b){a=a-b;}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double mag(V a){return sqrt(dot(a,a));}
inline uint64_t key3(int x,int y,int z){constexpr uint64_t mask=(1u<<21)-1;return ((uint64_t(x)&mask)<<42)|((uint64_t(y)&mask)<<21)|(uint64_t(z)&mask);}
// One fixed box per solver process. All six faces, edges and corners participate.
static V boardMin{},boardMax{};
extern "C" void sf_target_bounds(const V* low,const V* high){boardMin=*low;boardMax=*high;}
inline bool planeContact(int plane,V p,double radius,V& normal,double& distance){
 if(plane==1){normal={0,0,1};distance=p.z;return distance<radius;}
 const V lo=boardMin,hi=boardMax;
 if(p.x<lo.x-radius || p.x>hi.x+radius || p.y<lo.y-radius || p.y>hi.y+radius || p.z<lo.z-radius || p.z>hi.z+radius)return false;
 if(p.x<=lo.x && p.y>=lo.y && p.y<=hi.y && p.z>=lo.z && p.z<=hi.z){normal={-1,0,0};distance=lo.x-p.x;return distance<radius;}
 V d=p-V{std::clamp(p.x,lo.x,hi.x),std::clamp(p.y,lo.y,hi.y),std::clamp(p.z,lo.z,hi.z)};
 double ds=dot(d,d);
 if(ds>0){distance=sqrt(ds);normal=d*(1./distance);return distance<radius;}
 const double face[]={p.x-lo.x,hi.x-p.x,p.y-lo.y,hi.y-p.y,p.z-lo.z,hi.z-p.z};
 static const V normals[]={{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
 auto id=std::min_element(face,face+6)-face;distance=-face[id];normal=normals[id];return true;
}
struct B {int a,b;double L,k,A,ft,gc,plastic=0,damage=0;V tang{},normal{};};
#include "interface.hpp"
struct Engine {
 Interface interface; std::vector<Patch> patches;
 unsigned brokenCount=0;
 int N; double h, ks, cap0,capH,maxplastic,mu,muW,gammaW,gamma,gammaC,g,initialAlpha;
 std::vector<double> m,r,I;std::vector<B> bonds;std::vector<V> x,v,w,force,torque;
 std::vector<std::vector<int>> adj; std::vector<double> alpha;
 std::unordered_map<uint64_t,std::vector<int>> bins;std::vector<std::pair<int,int>> contacts;std::vector<V> searchState;
 double wallX=0,wallY=0,wallZ=0,floorX=0,floorY=0,floorZ=0,fracture=0,plasticWork=0,visc=0,fric=0,elastic=0,wallElastic=0,wallPeak=0,pairCount=0,wContact=0,penetration=0,shearWork=0,firstWall=-1,firstBreak=-1,clock=0;
 Engine(int n,int nb,const V* X,const V* vel,const V* ang,const double* mass,const double* radius,const int* edges,const double* props,const double* q):
 N(n),h(q[0]),ks(q[1]),cap0(q[2]),capH(q[3]),maxplastic(q[4]),mu(q[5]),muW(q[6]),gammaW(q[7]),gamma(q[8]),gammaC(q[9]),g(q[10]),initialAlpha(q[11]),m(mass,mass+n),r(radius,radius+n),I(n),x(X,X+n),v(vel,vel+n),w(ang,ang+n),force(n),torque(n),adj(n),alpha(n){
   patches.resize(2*N);
   for(int i=0;i<N;i++)I[i]=.4*m[i]*r[i]*r[i];
   for(int e=0;e<nb;e++){const double* p=props+e*5;int a=edges[e*2],b=edges[e*2+1];
    B bond={a,b,p[0],p[1],p[2],p[3],p[4]};V dx=x[b]-x[a];bond.normal=dx*(1./mag(dx));bonds.push_back(bond);adj[a].push_back(e);adj[b].push_back(e);}
 }
 void couple(int a,int b,V dir,V F,double half){force[a]+=F;force[b]-=F;V t=cross(dir,F)*half;torque[a]+=t;torque[b]+=t;}
 bool bonded(int a,int b){for(int e:adj[a]){const B& s=bonds[e];if(s.damage<1 && (s.a==b||s.b==b))return true;}return false;}
 void neighbors(){
   bins.clear();contacts.clear();double cell=2.0**std::max_element(r.begin(),r.end())+.45*h;
   for(int i=0;i<N;i++){
     V p=x[i];int X=floor(p.x/cell),Y=floor(p.y/cell),Z=floor(p.z/cell);
     for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){
      auto it=bins.find(key3(X+dx,Y+dy,Z+dz));if(it==bins.end())continue;
      for(int j:it->second)if(dot(p-x[j],p-x[j])<std::pow(r[i]+r[j]+.45*h,2))contacts.emplace_back(j,i);
     }
     bins[key3(X,Y,Z)].push_back(i);
   }searchState=x;
 }
 void step(double dt){
   double E=0, contactE=0;std::fill(torque.begin(),torque.end(),V{});
   for(int i=0;i<N;i++) force[i]={0,0,-g*m[i]};
   // Integrate in a corotating bond frame. Equal/opposite forces act at one common contact point.
   for(B& b:bonds){int a=b.a,j=b.b;V dx=x[j]-x[a];double l=mag(dx);if(b.damage>=1 && l>=b.L*(1+b.plastic))continue;V n=dx*(1./l);
    double normalRate=dot(v[j]-v[a],n);
    V rel=v[j]-v[a]-cross(w[j]+w[a],n)*(.5*l);
    V slip=rel-n*dot(rel,n);
    V twist=cross(b.normal,n);
    b.tang+=cross(twist,b.tang);b.tang-=n*dot(b.tang,n);b.normal=n;b.tang+=slip*dt;
    double elong=l-b.L*(1+b.plastic), critical=(cap0+capH*(initialAlpha-3*b.plastic))*b.A;
    if(elong< -critical/b.k && b.plastic> -maxplastic){
       double dp=std::min(b.plastic+maxplastic,(-elong-critical/b.k)/(b.L+3*capH*b.A/b.k));
       b.plastic-=dp;plasticWork+=(critical+1.5*capH*b.A*dp)*b.L*dp;elong+=dp*b.L;
    }
    double tension=std::max(0.,elong),compression=-std::min(0.,elong)*b.k;
    double strength=b.ft*b.A, onset=strength/b.k, end=std::max(1.03*onset,2*b.gc/b.ft);
    double delta=sqrt(tension*tension+ks*dot(b.tang,b.tang));
    if(delta>onset && b.damage<1){
      double d=std::clamp(end*(delta-onset)/(delta*(end-onset)),b.damage,1.);
      if(d>b.damage){
        // Exact area under the linear loading/unloading envelope (work per failed bond).
        auto dissipated=[&](double D){double ratio=onset*end/(end-D*(end-onset));return .5*strength*end*(ratio-onset)/(end-onset);};
        fracture+=dissipated(d)-dissipated(b.damage);if(d>=1 && b.damage<1)++brokenCount; b.damage=d;
        if(d==1 && firstBreak<0)firstBreak=clock;
      }
    }
    double live=1-b.damage, kt=b.k*ks*live;
    double damping=2*gamma*sqrt(b.k*m[a]*m[j]/(m[a]+m[j]))*(elong<0?1:live);
    V tangent=b.tang*kt;
    V f=n*(b.k*(elong<0?elong:elong*live)+damping*normalRate)+tangent;
    visc+=dt*damping*normalRate*normalRate;
    couple(a,j,n,f,l*.5);
    E+=.5*b.k*(std::min(0.,elong)*std::min(0.,elong)+live*tension*tension)+.5*kt*dot(b.tang,b.tang);
   }
   bool rebuild=searchState.empty();
   if(!rebuild)for(int i=0;i<N;i++)if(dot(x[i]-searchState[i],x[i]-searchState[i])>std::pow(.21*h,2)){rebuild=true;break;}
   if(rebuild)neighbors();
   for(auto& pair:contacts){int i=pair.first,j=pair.second;V dx=x[j]-x[i];double l=mag(dx),dep=r[i]+r[j]-l;
    if(dep<=0)continue;
    V n=dx*(1./l);V rel=v[j]-v[i]-cross(w[j]+w[i],n)*(.5*l);double vn=dot(rel,n);
    double mass=m[i]*m[j]/(m[i]+m[j]),k=.48*(m[i]+m[j])*1.e6/(220*h*h);
    double fn=std::max(0.,k*dep-2*gammaC*sqrt(k*mass)*vn);
    V vt=rel-n*vn;double ut=mag(vt);
    double ft=std::min(mu*fn,.25*mass*ut/dt);
    V F=n*(-fn)+vt*(ft/std::max(1e-12,ut));couple(i,j,n,F,.5*l);pairCount+=fn*dt;
    visc+=std::max(0.,(k*dep-fn)*vn*dt);fric+=ft*ut*dt;contactE+=.5*k*dep*dep;
   }
   double reaction=0;interface.storage=0;
   for(int i=0;i<N;i++){
    for(int plane=0;plane<2;plane++){
      V n;double s;Patch &patch=patches[2*i+plane];
      if(!planeContact(plane,x[i],r[i]+interface.release,n,s)){
          patch=Patch{};continue;
      }
      double dep=std::max(0.,r[i]-s);
      V lever=n*(-s),u=v[i]+cross(w[i],lever);double vn=dot(u,n);V t=u-n*vn;double vt=mag(t);
      double k=1.8*m[i]*1.e6/(220*h*h),c=2*gammaW*sqrt(k*m[i]);
      double fn=dep>0 ? std::max(0.,k*dep-c*vn):0.,ft=std::min(muW*fn,.23*m[i]*vt/dt);
      V f=n*fn-t*(ft/std::max(vt,1e-12));V moment=cross(lever,f);
      interface.apply(patch,plane,n,s-r[i],fn,r[i],m[i],v[i],w[i],dt,f,moment);
      force[i]+=f;torque[i]+=moment;
      visc+=std::max(0.,(k*dep-fn)*vn*dt);fric+=ft*vt*dt;contactE+=.5*k*dep*dep;
      if(!plane){wallX+=f.x*dt;wallY+=f.y*dt;wallZ+=f.z*dt;reaction+=fn;wContact+=fn*dt;penetration=std::max(penetration,dep);if(firstWall<0 && fn>0)firstWall=clock;}
      else{floorX+=f.x*dt;floorY+=f.y*dt;floorZ+=f.z*dt;}
    }
    v[i]+=force[i]*(dt/m[i]);w[i]+=torque[i]*(dt/I[i]);x[i]+=v[i]*dt;
   }
   wallPeak=std::max(wallPeak,reaction);elastic=E;wallElastic=contactE;clock+=dt;
 }
};
extern "C" {
 void* sf_start(int n,int nb,const V*x,const V*v,const V*w,const double*m,const double*r,const int*e,const double*p,const double*q){return new Engine(n,nb,x,v,w,m,r,e,p,q);}
 void sf_advance(Engine*s,double dt,int n){for(int i=0;i<n;i++)s->step(dt);}
 void sf_dump(Engine*s,V*x,V*v,V*w,double* b,double* stats){
   std::copy(s->x.begin(),s->x.end(),x);std::copy(s->v.begin(),s->v.end(),v);std::copy(s->w.begin(),s->w.end(),w);
   for(auto& edge:s->bonds){*b++=edge.damage;*b++=edge.plastic;*b++=edge.tang.x;*b++=edge.tang.y;*b++=edge.tang.z;}
   double vals[]={s->wallX,s->wallY,s->wallZ,s->floorX,s->floorY,s->floorZ,s->fracture,s->plasticWork,s->visc,s->fric,s->elastic,s->wallElastic,s->wallPeak,s->pairCount,s->penetration,s->firstWall,s->firstBreak};
   std::copy(vals,vals+17,stats);
 }
 void sf_restore(Engine*s,const double* state,double t){
    for(auto& b:s->bonds){b.damage=*state++;b.plastic=*state++;b.tang={state[0],state[1],state[2]};state+=3;}
    s->clock=t;
 }
 void sf_free(Engine*s){delete s;}
}
