// Cell-integrated SI units. The two conserved variables are deposited mass and enthalpy.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
using std::vector;
constexpr double tiny=1e-24;
struct Phase {double t,l,i;};
struct Solver {
 int n,k,nn,nv; double dx,dt,end,ts,ta,tb,tw,ri,rw,ci,cw,L,air,entry,grav,cap;
 double transfer,feed,fall,throat,seal,pin,expandedToFilm=0,maxOverflow=0,batch=0;
 vector<double> areaS;
 vector<double> h,rho,m0,vol,dz,k0,m,H,T,liq,ice,cond,capLeft,change,f,fh,ft,fl,fi,wet;
 struct Drop{double t,d,x,y,m;vector<double>w;};vector<Drop> drops;
 double incoming=0,qa=0,qb=0,qs=0,out=0,outH=0,internal=0,H0=0,filmInto=0;
 int state=0;std::ofstream ledger,frames;
 static double sum(const vector<double>&v){return std::accumulate(v.begin(),v.end(),0.);}
 static void read(const char* path,vector<double>&v){std::ifstream a(path,std::ios::binary);a.read((char*)v.data(),v.size()*sizeof(double));if(!a)throw std::runtime_error(path);}
 Phase phase(double e,double mass,double sk) const{
   double l=std::clamp(e/L,0.,mass),i=mass-l;
   double t=e<0?e/std::max(tiny,(sk+i)*ci):(e>mass*L?(e-mass*L)/std::max(tiny,sk*ci+l*cw):0.);
   return {t,l,i};
 }
 Solver(){
   std::ifstream p("params.txt"); p>>n>>k>>dx>>dt>>end>>ts>>ta>>tb>>tw>>ri>>rw>>ci>>cw>>L>>air>>entry>>grav>>cap>>transfer>>feed>>fall>>throat>>seal>>pin;
   if(!p||dt<=0)throw std::runtime_error("invalid input");nn=n*n;nv=nn*k;
   areaS.resize(nn);read("area.bin",areaS);h.resize(nn);rho.resize(nv);read("height.bin",h);read("density.bin",rho);
   for(auto v:{&m0,&vol,&k0,&H,&m,&T,&liq,&ice,&cond,&change,&capLeft})v->resize(nv);
   for(auto v:{&dz,&f,&fh,&fl,&fi,&ft,&wet})v->resize(nn);
   for(int j=0;j<nn;j++){dz[j]=h[j]/k;for(int z=0;z<k;z++){
     int a=j*k+z;vol[a]=dx*dx*dz[j];m0[a]=rho[a]*vol[a];H[a]=ci*m0[a]*ts;
     double r=rho[a]*.001;k0[a]=r<.156?.023+.234*r:.138-1.01*r+3.233*r*r;
   }}
   H0=sum(H);
   Drop d;while(p>>d.t>>d.d>>d.x>>d.y){
     d.m=rw*M_PI/6*std::pow(d.d,3);batch+=d.m;d.w.resize(nn);
     for(int j=0;j<nn;j++){double x=((j/n+.5)-n*.5)*dx-d.x,y=((j%n+.5)-n*.5)*dx-d.y;
       double rr=(x*x+y*y)/std::pow(.90*d.d,2);d.w[j]=std::pow(std::max(0.,1.-rr),1.5);}
     double tot=sum(d.w);for(auto &v:d.w)v/=tot;drops.push_back(d);
   }
 }
 void decode(){
   for(int a=0;a<nv;a++){auto p=phase(H[a],m[a],m0[a]);T[a]=p.t;liq[a]=p.l;ice[a]=p.i;
     cond[a]=k0[a]+.55*p.l/(rw*vol[a])+1.10*p.i/(ri*vol[a]);
     capLeft[a]=std::max(0.,(vol[a]-(m0[a]+p.i)/ri-p.l/rw)*rw);
   }
   for(int j=0;j<nn;j++){auto p=phase(fh[j],f[j],0);ft[j]=p.t;fl[j]=p.l;fi[j]=p.i;
     wet[j]=std::min(1.,f[j]/(rw*areaS[j]*.00007));}
 }
 void heat(double step){
   std::fill(change.begin(),change.end(),0.);
   auto face=[&](int a,int b,double geometry){
     double q=2*cond[a]*cond[b]/(cond[a]+cond[b])*geometry*(T[b]-T[a])*step;
     change[a]+=q;change[b]-=q;internal+=std::abs(q);
   };
   for(int j=0;j<nn;j++){
     double thickness=dz[j];int top=j*k;int bottom=top+k-1;
     for(int z=0;z<k;z++){
       int a=top+z;
       if(z+1<k)face(a,a+1,dx*dx/thickness);
       if(j/n+1<n)face(a,a+n*k,.5*(thickness+dz[j+n]));
       if(j%n+1<n)face(a,a+k,.5*(thickness+dz[j+1]));
       int sides=(j/n==0)+(j/n==n-1)+(j%n==0)+(j%n==n-1);
       if(sides){double q=2*cond[a]*thickness*sides*(ts-T[a])*step;change[a]+=q;qs+=q;}
     }
     double base=2*cond[bottom]*dx*dx/thickness*(tb-T[bottom])*step;
     change[bottom]+=base;qb+=base;
     double env=air*areaS[j]*(1-wet[j])*(ta-T[top])*step;change[top]+=env;qa+=env;
     if(f[j]>tiny){
       double af=air*areaS[j]*wet[j]*(ta-ft[j])*step;
       af=std::max(af,f[j]*ci*ta-fh[j]);fh[j]+=af;qa+=af;
       // Limit each film/porous-face exchange by equilibrium to avoid thin-film overshoot.
       auto fp=phase(fh[j],f[j],0);
       auto eq=phase(H[top]+fh[j],m[top]+f[j],m0[top]);
       double emin=f[j]*ci*std::min(eq.t,0.), emax=f[j]*(L+cw*std::max(eq.t,0.));
       if(eq.t<0)emax=emin;else if(eq.t>0)emin=emax;
       double q=2*cond[top]*dx*dx/thickness*wet[j]*(fp.t-T[top])*step;
       if(q>0)q=std::min({q,std::max(0.,fh[j]-emin),std::max(0.,(m0[top]+ice[top])*ci*(std::max(eq.t,0.)-T[top]))});
       else q=-std::min(-q,std::max(0.,emax-fh[j]));
       change[top]+=q;fh[j]-=q;filmInto+=q;
     }
   }
   for(int a=0;a<nv;a++)H[a]+=change[a];
 }
 void transport(double step){
   // Donor limits use the liquid present before this sweep. Incoming flow cannot hop twice.
   for(int j=0;j<nn;j++){
     int a=j*k;double area=dx*dx;
     double infil=std::min({fl[j],capLeft[a],step*entry*rw*areaS[j]*wet[j]*std::pow(1.+ice[a]/(throat*(ri*vol[a]-m0[a])), -3.)*std::exp(-fi[j]/(ri*areaS[j]*seal))});
     double e=infil*(L+cw*std::max(ft[j],0.));f[j]-=infil;fh[j]-=e;fl[j]-=infil;
     m[a]+=infil;H[a]+=e;capLeft[a]-=infil;
   }
   // Local inertial speed limits a viscous gravity film. Pair relaxation moves liquid
   // toward a common free-surface elevation while conserving mass and donor enthalpy.
   if(sum(fl)>1e-14 || sum(f)>1e-10){
     const int sub=std::max(1,int(std::ceil(step/.004)));
     double ds=step/sub,A=dx*dx;
     auto pair=[&](int a,int b){
       if(f[a]+(b>=0?f[b]:0.)<=tiny)return;
       auto heightFilm=[&](int j){auto p=phase(fh[j],f[j],0);return (p.l/rw+p.i/ri)/A;};
       double right=b>=0?h[b]+heightFilm(b):h[a]-.16*dx;
       double excess=h[a]+heightFilm(a)-right;
       if(excess<0&&b>=0){std::swap(a,b);excess=-excess;}
       excess-=pin*dx;if(excess<=0)return;
       auto p=phase(fh[a],f[a],0);if(p.l<1e-17)return;
       double depth=p.l/(rw*A);
       double D=std::min(9.81*depth*depth*depth/(3*1.79e-6),dx*std::sqrt(9.81*depth));
       double relax=.5*(-std::expm1(-2*D*ds/A));
       double dm=std::min(p.l,rw*A*relax*excess),e=dm*(L+cw*std::max(0.,p.t));
       f[a]-=dm;fh[a]-=e;if(b>=0){f[b]+=dm;fh[b]+=e;}else{out+=dm;outH+=e;}
     };
     for(int u=0;u<sub;u++)for(int idx=0;idx<nn;idx++){
       int j=u%2?nn-1-idx:idx;
       if(j/n+1<n)pair(j,j+n);else pair(j,-1);
       if(j%n+1<n)pair(j,j+1);else pair(j,-1);
       if(j/n==0)pair(j,-1);if(j%n==0)pair(j,-1);
     }
   }
   for(int a=0;a<nv;a++){
     if(liq[a]<=tiny)continue;
     int j=a/k,z=a%k;
     auto saturation=[&](int b){return std::max(0.,liq[b]/std::max(tiny,rw*(vol[b]-(m0[b]+ice[b])/ri))-.045)/.955;};
     double s=saturation(a),open=std::max(0.,1.-ice[a]/std::max(tiny,ri*vol[a]-m0[a]));
     for(int dir=0;dir<6;dir++){
       int b=a;double length=dx,area=dz[j]*dx,drift=0;
       switch(dir){
         case 0:if(z+1==k)b=-1;else b++;length=dz[j];area=dx*dx;drift=grav*s*s;break;
         case 1:if(!z)continue;b--;length=dz[j];area=dx*dx;break;
         case 2:if(! (j/n))continue;b-=n*k;break;case 3:if(j/n+1==n)continue;b+=n*k;break;
         case 4:if(! (j%n))continue;b-=k;break;case 5:if(j%n+1==n)continue;b+=k;break;
       }
       double flux=drift+(b<0?0.:cap*(s-saturation(b))/length);
       double dm=std::min(liq[a],rw*area*step*open*open*std::max(0.,flux));
       if(b>=0)dm=std::min(dm,capLeft[b]);if(dm<=0)continue;
       double e=dm*(L+cw*std::max(0.,T[a]));m[a]-=dm;H[a]-=e;liq[a]-=dm;capLeft[a]+=dm;
       if(b<0){out+=dm;outH+=e;}else{m[b]+=dm;H[b]+=e;capLeft[b]-=dm;}
     }
   }
 }
 static double smooth(double u){u=std::clamp(u,0.,1.);return u*u*(3.-2.*u);}
 void relieve(){
   // Freeze expansion displaces water upward through adjacent cells at its donor enthalpy.
   // If the tentative phase inversion consumed the last liquid, expel that portion
   // before solidification and reinvert H. Previously frozen skeleton stays fixed.
   for(int j=0;j<nn;j++)for(int z=k-1;z>=0;z--){
     int a=j*k+z;if(m[a]<=0)continue;
     Phase p=phase(H[a],m[a],m0[a]);double pore=vol[a]-m0[a]/ri;
     double excess=p.i/ri+p.l/rw-pore;
     if(excess<=1e-24)continue;
     double dm=p.i/ri>=pore ? m[a]-ri*pore : excess*rw;
     dm=std::clamp(dm,0.,m[a]);double en=dm*(L+cw*std::max(p.t,0.));
     m[a]-=dm;H[a]-=en;
     if(z){m[a-1]+=dm;H[a-1]+=en;}else{f[j]+=dm;fh[j]+=en;expandedToFilm+=dm;}
     Phase left=phase(H[a],m[a],m0[a]);
     maxOverflow=std::max(maxOverflow,left.i/ri+left.l/rw-pore);
   }
 }
 void dump(double t){
   char path[80];snprintf(path,sizeof(path),"raw_%04d.bin",state);
   std::ofstream o(path,std::ios::binary);for(auto v:{&m,&H,&f,&fh})o.write((char*)v->data(),v->size()*sizeof(double));
   frames<<state++<<","<<t<<"\n";frames.flush();
 }
 void run(){
   ledger.open("budget.csv");ledger<<std::setprecision(16)<<"time_s,input_kg,liquid_kg,new_ice_kg,out_kg,film_liquid_kg,film_ice_kg,initial_H_J,input_sensible_J,input_latent_J,air_J,slate_J,sides_J,out_H_J,internal_face_abs_J,film_to_snow_J,released_latent_J,total_H_J,mass_residual_kg,energy_residual_J,dispenser_kg,drop_kg,pore_liquid_kg,pore_ice_kg,batch_residual_kg,ice_volume_m3,film_ice_volume_m3,expelled_to_surface_kg,max_post_relief_overfill_m3\n";
   frames.open("snapshot_times.csv");frames<<std::setprecision(12)<<"id,time_s\n";
   vector<double> times; std::ifstream schedule("times.txt");double st;
   while(schedule>>st)times.push_back(st);times.push_back(end);
   std::sort(times.begin(),times.end());times.erase(std::unique(times.begin(),times.end(),[](double a,double b){return std::abs(a-b)<1e-8;}),times.end());double t=0;int it=0;size_t next=0;
   for(;;){
     decode();double li=sum(liq)+sum(fl),ic=sum(ice)+sum(fi),hh=sum(H)+sum(fh);
     double mr=incoming-li-ic-out,er=hh-H0-incoming*(L+cw*tw)-qa-qb-qs+outH;
     double stock=0;
     for(auto &d:drops)stock+=d.m*(1-smooth((t-d.t+fall+feed)/feed));
     double drop=0;for(auto &d:drops)drop+=d.m*(smooth((t-d.t+fall+feed)/feed)-smooth((t-d.t)/transfer));
     ledger<<t<<','<<incoming<<','<<li<<','<<ic<<','<<out<<','<<sum(fl)<<','<<sum(fi)<<','<<H0<<','<<incoming*cw*tw<<','<<incoming*L<<','<<qa<<','<<qb<<','<<qs<<','<<outH<<','<<internal<<','<<filmInto<<','<<ic*L<<','<<hh<<','<<mr<<','<<er<<','<<stock<<','<<drop<<','<<sum(liq)<<','<<sum(ice)<<','<<batch-stock-drop-li-ic-out<<','<<ic/ri<<','<<sum(fi)/ri<<','<<expandedToFilm<<','<<maxOverflow<<'\n';
     if(std::abs(mr)>3e-13||std::abs(er)>1e-6||!std::isfinite(er))throw std::runtime_error("closure");
     bool finish=t>=end-1e-8||(t>drops.back().t+transfer && li<1e-14);
     if(finish||t+1e-9>=times[next]){dump(t);next++;}
     if(finish)break;
     double step=std::min(dt,times[next]-t);
     for(auto &d:drops)for(double event:{d.t,d.t+transfer})if(event>t+1e-9)step=std::min(step,event-t);
     for(auto &d:drops){
       double dm=d.m*(smooth((t+step-d.t)/transfer)-smooth((t-d.t)/transfer));
       if(dm>0){for(int j=0;j<nn;j++){double v=d.w[j]*dm;f[j]+=v;fh[j]+=v*(L+cw*tw);}incoming+=dm;}
     }
     decode();transport(step);relieve();decode();heat(step);relieve();t+=step;it++;
   }
   std::cout<<it<<" steps, "<<state<<" snapshots, "<<t<<" s\n";
 }
};
int main(){Solver s;s.run();return 0;}

