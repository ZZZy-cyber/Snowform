// Coarse active-band MPM and resolved rigid ski contact, SI (m, kg, s).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include "snowform_pore.hpp"
using std::sqrt;
static inline double maximum(double a,double b){return std::max(a,b);}
static inline double minimum(double a,double b){return std::min(a,b);}
static inline double clip(double a,double lo,double hi){return std::clamp(a,lo,hi);}
#define FN inline
#include "demo3_scalar.inc"
#include "accessory_sdf.hpp"

static double random01(uint32_t h){
    h ^= h>>16; h*=0x21f0aaadu; h^=h>>15; h*=0x735a2d97u; h^=h>>15;
    return (h+.5)/4294967296.;
}
struct Pose {V o,a,b,c;};
struct Node {V old{},mom{},force{};double mass=0;int step=0;};
struct Point {
    int source,state=1, links=0, totalLinks=0;
    double density, volume, airR, J=1,alpha=0,quiet=0;
    std::array<double,9> dev{};
    bool directlyHit=false, wasFlying=false;
};
struct Engine {
    AccessoryField accessory; int accessoryRows=0; double accessoryWork=0;
    int nx,ny,layers,frame=0,step=0, nContact=0, hitSources=0;
    double x0,y0,h,dz,dx; int gx,gy,gz=89;
    double minz=-1.2;
    std::vector<double> initial, surface, depositMass, supportAlpha, supportPressure, depositVolume;
    std::vector<int> supportCells,birthSteps,replayIDs,replaySteps;
    size_t replayCursor=0;
    double supportWork=0, maxSupportSink=0, projectionTravel=0, maxPositionCorrection=0;
    int projectedCount=0;
    static constexpr double supportThickness=.065, supportRho=260.;
    std::vector<int> excavated, index, activeNodes;
    std::vector<V> x,v,w,rest,body,torque;
    std::vector<double> m;
    std::vector<Point> particles;
    std::vector<Node> grid;
    std::vector<B> bonds;
    std::vector<V> bondForce,bondTorque;
    std::vector<double> stations,widths;
    double fracture=0,plasticWork=0,visc=0,firstBreak=-1,clock=0,externalWork=0;
    double contactKinetic=0,cutMass=0,landedMass=0,poreWork=0,peakZ=0,groundLoss=0;
    double lowerMass=0,lostMass=0;
    V contactImpulse{};
    unsigned brokenCount=0;
    int mode;
    int depositI0=100000,depositI1=0,depositJ0=100000,depositJ1=0;
    double reposeTravel=0;
    Engine(int nx_,int ny_,double x0_,double y0_,double h_,double dz_,int layers_,double dx_,const double* heights,int ns,const double* st,const double* widths_,int on):
        nx(nx_),ny(ny_),layers(layers_),x0(x0_),y0(y0_),h(h_),dz(dz_),dx(dx_),
        gx(int(nx*h/dx)+5),gy(int(ny*h/dx)+5),
        initial(heights,heights+nx*ny),surface(initial),depositMass(nx*ny),
        supportAlpha(nx*ny),supportPressure(nx*ny),depositVolume(nx*ny),excavated(nx*ny),index(nx*ny*layers,-1),grid(size_t(gx)*gy*gz),
        stations(st,st+ns),widths(widths_,widths_+ns),mode(on){}
    int cell(int i,int j)const{return j*nx+i;}
    int col(V q)const{
        int i=std::clamp(int(std::floor((q.x-x0)/h+.5)),0,nx-1);
        int j=std::clamp(int(std::floor((q.y-y0)/h+.5)),0,ny-1);
        return cell(i,j);
    }
    double width(double u)const{
        auto it=std::upper_bound(stations.begin(),stations.end(),u);
        int k=std::clamp(int(it-stations.begin())-1,0,int(stations.size())-2);
        double q=clip((u-stations[k])/(stations[k+1]-stations[k]),0,1);
        return widths[k]*(1-q)+widths[k+1]*q;
    }
    static double rocker(double u){return .117*std::pow(maximum((u-.535)/.295,0),2)+.043*std::pow(maximum((-.65-u)/.18,0),2);}
    static double rockSlope(double u){return .234/.295*maximum((u-.535)/.295,0)-.086/.18*maximum((-.65-u)/.18,0);}
    static double thick(double u){return .0045+.010*maximum(0.,1-u*u/.64);}
    static V world(const Pose& p,V loc){return p.o+p.a*loc.x+p.b*loc.y+p.c*loc.z;}
    static V local(const Pose& p,V q){V d=q-p.o;return {dot(d,p.a),dot(d,p.b),dot(d,p.c)};}
    void activate(int i,int j,int k){
        int ci=cell(i,j),id=ci*layers+k;
        int n=int(x.size());
        double xx=x0+(i+.66*(random01(id*13+1)-.5))*h;
        double yy=y0+(j+.66*(random01(id*13+2)-.5))*h;
        double depth=(k+.5+.46*(random01(id*13+3)-.5))*dz;
        V pt{xx,yy,initial[ci]-depth-supportSink(ci)};
        double texture=.5+.24*std::sin(16*xx+7*yy+6*depth)+.20*std::sin(10*yy-4*xx)+.06*(2*random01(id)-1);
        double rho=(k>=5?242.+25*texture:93.+25*texture+2*k);
        double vol=h*h*dz,mass=rho*vol;
        Point p{};p.source=id;p.density=rho;p.volume=vol;
        p.airR=.00024*std::pow(53.,.52*texture+.48*random01(id*37+8));
        x.push_back(pt);rest.push_back(pt);v.push_back({});w.push_back({});m.push_back(mass);
        particles.push_back(p);body.push_back({});torque.push_back({});
        index[id]=n;birthSteps.push_back(step);cutMass+=mass;if(k>=5)lowerMass+=mass;
        // Finite contacts in a heterogeneous, weak neck network, formed in the rest bed.
        const int offsets[6]={-layers,layers,-nx*layers,nx*layers,-1,1};
        for(int offset:offsets){
            int id2=id+offset;
            if(id2<0||id2>=int(index.size())||index[id2]<0)continue;
            if(std::abs(offset)==1 && id/layers!=id2/layers)continue;
            int other=index[id2];if(particles[other].state!=1)continue;
            V separation=rest[other]-pt;double L=mag(separation);
            if(L>1.58*h||L<.36*dz||mag(x[other]-rest[other])>.08*h)continue;
            double sample=random01(uint32_t(id)*7193u+uint32_t(id2)*10427u);
            if(sample>.16+.65*texture*texture)continue;
            double area=.40*std::pow(vol,2./3.), young=13000.+17000.*texture;
            double strength=130.+460.*texture;
            double fractureEnergy=.15+.85*texture; // J/m², scenario assumption
            B b{n,other,L,young*area/L,area,strength,fractureEnergy};
            b.normal=separation*(1/L);bonds.push_back(b);bondForce.push_back({});bondTorque.push_back({});
            particles[n].links++;particles[other].links++;
            particles[n].totalLinks++;particles[other].totalLinks++;
        }
    }
    double supportSink(int ci)const{return supportThickness*(1-std::exp(-supportAlpha[ci]));}
    void loadSupport(int ci,double impulse){
        // Effective compressive stress filtered over the local porous contact time.
        // Use the same basal impulse that changes the material point momentum.
        if(impulse<=0)return;
        if(supportPressure[ci]==0)supportCells.push_back(ci);
        supportPressure[ci]+=impulse/(h*h*.009);
    }
    void consolidate(double dt){
        int live=0;
        for(int ci:supportCells){
            double P=supportPressure[ci];
            const double cap=1550.,hard=24500.;
            double target=clip((P-cap)/hard,0.,.45);
            double old=supportAlpha[ci];
            if(target>old){
                // Rate-limited compressive cap of a laterally confined finite layer;
                // reference volume and mass stay fixed, thickness follows exp(-alpha).
                double updated=old+(target-old)*(1-std::exp(-dt/.009));
                supportAlpha[ci]=updated;
                double dh=supportThickness*(std::exp(-old)-std::exp(-updated));
                surface[ci]-=dh;supportWork+=P*dh*h*h;
                maxSupportSink=maximum(maxSupportSink,supportSink(ci));
            }
            supportPressure[ci]=P*std::exp(-dt/.009);
            if(supportPressure[ci]>.10)supportCells[live++]=ci;else supportPressure[ci]=0;
        }
        supportCells.resize(live);
    }
    void wake(const Pose& p){
        // An intact column changes representation only when the moving lower edge
        // intersects it. All overburden is transferred with exactly zero velocity.
        double spanX=.84*std::abs(p.a.x)+.17,spanY=.84*std::abs(p.a.y)+.17;
        int il=std::max(1,int((p.o.x-spanX-x0)/h)),ih=std::min(nx-2,int((p.o.x+spanX-x0)/h)+1);
        int jl=std::max(1,int((p.o.y-spanY-y0)/h)),jh=std::min(ny-2,int((p.o.y+spanY-y0)/h)+1);
        for(int j=jl;j<=jh;j++)for(int i=il;i<=ih;i++){
            int ci=cell(i,j);double xx=x0+i*h-p.o.x,yy=y0+j*h-p.o.y;
            double u=(xx*p.a.x+yy*p.a.y)/(p.a.x*p.a.x+p.a.y*p.a.y);
            const double footprint=1.55*h;
            if(std::abs(u)>.83+footprint)continue;
            u=clip(u,-.83,.83);
            double r=rocker(u),ww=width(u);
            double lateral=(-p.a.y*(xx-p.c.x*r)+p.a.x*(yy-p.c.y*r))/std::hypot(p.a.x,p.a.y);
            double bproj=std::hypot(p.b.x,p.b.y);
            if(std::abs(lateral)>ww*bproj+footprint)continue;
            // Bound the solid below the board over the interpolation footprint.
            // Add only the material intersected down to the free-support buffer.
            double below=1.e10;
            for(double du: {-footprint,0.,footprint}){
                double sampleU=clip(u+du,-.83,.83),wmax=width(sampleU);
                double across=clip((lateral+footprint)/bproj,-wmax,wmax);
                below=minimum(below,world(p,{sampleU,across,rocker(sampleU)}).z);
            }
            double intact=initial[ci]-supportSink(ci);
            int n=std::clamp(int(std::ceil((intact-below+.002)/dz)),0,layers);
            for(int k=excavated[ci];k<n;k++){
                activate(i,j,k);surface[ci]-=dz;++excavated[ci];
            }
        }
    }
    void bondStep(size_t e,double dt){
        B& b=bonds[e]; auto& pa=particles[b.a];auto& pb=particles[b.b];
        if(b.damage>=1||pa.state==3||pb.state==3)return;
        const double cap0=680.,capH=9700.,initialAlpha=0.,maxplastic=.39,ks=.32,gamma=.20;
        double E=0;
        // Original terminal Demo 3 damage/compaction law, including history and torque.
        auto integrate=[&](){
#include "demo3_bond.inc"
        };
        integrate();
        if(b.damage>=1){pa.links--;pb.links--;}
        V f=bondForce[e];body[b.a]+=f;body[b.b]-=f;
        torque[b.a]+=bondTorque[e];torque[b.b]+=bondTorque[e];
    }
    template<typename Visitor> void stencil(V p,Visitor visit){
        auto coord=[&](double q,double origin){return (q-origin)/dx+1.;};
        double g[3]={coord(p.x,x0),coord(p.y,y0),coord(p.z,minz)};
        int ix=int(std::floor(g[0])),iy=int(std::floor(g[1])),iz=int(std::floor(g[2]));
        if(ix<0||iy<0||iz<0||ix+1>=gx||iy+1>=gy||iz+1>=gz)return;
        double frac[3]={g[0]-ix,g[1]-iy,g[2]-iz};
        for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
            double wx=a?frac[0]:1-frac[0],wy=b?frac[1]:1-frac[1],wz=c?frac[2]:1-frac[2];
            int ni=((ix+a)*gy+(iy+b))*gz+iz+c;
            visit(ni,wx*wy*wz,V{(a?1.:-1.)*wy*wz/dx,(b?1.:-1.)*wx*wz/dx,(c?1.:-1.)*wx*wy/dx});
        }
    }
    bool boardSurface(V pos,const Pose& p,double grain,V& near,V& nw,double& dist)const{
        V q=local(p,pos);
        if(std::abs(q.x)>.83+grain||std::abs(q.y)>.075+grain||q.z<-.03||q.z>.16)return false;
        double u=clip(q.x,-.83,.83),y=clip(q.y,-width(u),width(u)),z=clip(q.z,rocker(u),rocker(u)+thick(u));
        near={u,y,z};V diff=q-near;dist=mag(diff);V normal;
        if(dist>grain)return false;
        if(dist>1.e-10){
            normal=diff*(1/dist);
            // Face normals include the longitudinal tip/tail rocker gradient.
            if(std::abs(normal.z)>.7){normal.x-=normal.z*rockSlope(u);normal=normal*(1/mag(normal));}
        } else {
            double above=rocker(u)+thick(u)-q.z,below=q.z-rocker(u),side=width(u)-std::abs(q.y);
            if(side<std::min(above,below)){normal={0,std::copysign(1.,q.y),0};dist=-side;}
            else {double sign=above<below?1.:-1.;normal={-rockSlope(u)*sign,0,sign};normal=normal*(1/mag(normal));dist=-std::min(above,below);}
        }
        nw=p.a*normal.x+p.b*normal.y+p.c*normal.z;
        return true;
    }
    bool closest(V pos,const Pose& p,double radius,V& location,V& normal,double& gap,bool* bootHit=nullptr)const{
        bool board=boardSurface(pos,p,radius,location,normal,gap);
        V q=local(p,pos),n;double d;
        bool boot=accessory.sample(q,radius,d,n);
        if(boot && (!board||d<gap)){
            gap=d;location=q-n*d;normal=p.a*n.x+p.b*n.y+p.c*n.z;
            if(bootHit)*bootHit=true;
            return true;
        }
        if(bootHit)*bootHit=false;
        return board;
    }
    void separate(int n,const Pose& p){
        // End-of-step geometric constraint. No artificial launch or restitution.
        // The velocities come from the impulse projection; this removes only residual overlap.
        const double radius=.39*dz;
        for(int j=0;j<12;j++){
            V closestPoint,nw;double gap;
            if(!closest(x[n],p,radius,closestPoint,nw,gap)||gap>=radius-.00002)return;
            double correction=radius-gap+.00002;
            x[n]+=nw*correction;projectedCount++;projectionTravel+=m[n]*correction;
            maxPositionCorrection=maximum(maxPositionCorrection,correction);
        }
    }
    void ski(int n,const Pose& p,const Pose& old,double dt){
        const double grain=.39*dz;V near,nw;double dist;
        bool bootHit=false;
        if(!closest(x[n],p,grain,near,nw,dist,&bootHit))return;
        V U=(world(p,near)-world(old,near))*(1/dt);
        V rel=v[n]-U; double vn=dot(rel,nw);
        // Demo 1 unilateral normal projection, Coulomb tangential projection;
        // finite penetration bias prevents sheet tunnelling without prescribing lift.
        double change=maximum(0.,-vn+.10*maximum(0.,grain-dist-.0005)/dt);
        if(change<=0)return;
        V tangent=rel-nw*vn;double speed=mag(tangent);
        double friction=bootHit?.19:.075;
        V dv=nw*change-tangent*(minimum(friction*change,speed)/maximum(speed,1.e-12));
        if(bootHit){accessoryRows++;accessoryWork+=m[n]*dot(U,dv);}
        externalWork+=m[n]*dot(U,dv);contactKinetic+=m[n]*(dot(v[n],dv)+.5*dot(dv,dv));
        contactImpulse+=dv*m[n];v[n]+=dv;++nContact;
        if(!particles[n].directlyHit){particles[n].directlyHit=true;hitSources++;}
    }
    void relaxDeposits(){
        // Fluxes act only on the mobile deposited inventory. The lower surface,
        // including freshly cut faces, cannot avalanche under this operation.
        if(depositI1<depositI0)return;
        int il=std::max(1,depositI0-2),ih=std::min(nx-2,depositI1+2);
        int jl=std::max(1,depositJ0-2),jh=std::min(ny-2,depositJ1+2);
        bool reverse=(step/16)%2;
        const double tangent=.6745; // 34 deg, scenario dry granular repose angle
        for(int jj=jl;jj<=jh;jj++)for(int ii=il;ii<=ih;ii++){
            int i=reverse?ih+il-ii:ii,j=reverse?jh+jl-jj:jj;
            int a=cell(i,j);
            const int offsets[4][2]={{1,0},{0,1},{1,1},{-1,1}};
            for(auto& offset:offsets){
                int b=cell(i+offset[0],j+offset[1]);
                int hi=surface[a]>surface[b]?a:b,lo=hi==a?b:a;
                double slopeExcess=surface[hi]-surface[lo]-h*tangent*std::hypot(offset[0],offset[1]);
                if(slopeExcess<=0||depositMass[hi]<1.e-12)continue;
                double depth=depositVolume[hi]/(h*h);
                if(depth<1.e-10)continue;
                double moved=minimum(.24*slopeExcess,depth);
                double dm=depositMass[hi]*(moved/depth);
                surface[lo]+=moved;surface[hi]-=moved;
                depositMass[hi]-=dm;depositMass[lo]+=dm;
                depositVolume[hi]-=moved*h*h;depositVolume[lo]+=moved*h*h;
                reposeTravel+=dm*h*std::hypot(offset[0],offset[1]);
                int li=lo%nx,lj=lo/nx;
                depositI0=std::min(depositI0,li);depositI1=std::max(depositI1,li);
                depositJ0=std::min(depositJ0,lj);depositJ1=std::max(depositJ1,lj);
            }
        }
    }
    void settle(int n,int ci){
        auto& p=particles[n];p.state=3;
        // Spread one parcel over a compact tent on the height field; densities
        // account for substrate consolidation versus loose redeposition.
        double rho=p.wasFlying?maximum(110.,p.density*1.10):p.density*std::exp(p.alpha);
        double depositedVolume=m[n]/rho;
        int ix=ci%nx,iy=ci/nx;
        depositI0=std::min(depositI0,ix-1);depositI1=std::max(depositI1,ix+1);
        depositJ0=std::min(depositJ0,iy-1);depositJ1=std::max(depositJ1,iy+1);
        if(ix==0||iy==0||ix==nx-1||iy==ny-1)lostMass+=m[n];
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            double weight=(i==0?.6:.2)*(j==0?.6:.2);
            int k=cell(std::clamp(ix+i,0,nx-1),std::clamp(iy+j,0,ny-1));
            surface[k]+=weight*depositedVolume/(h*h);depositMass[k]+=weight*m[n];depositVolume[k]+=weight*depositedVolume;
        }
        v[n]={};w[n]={};x[n].z=surface[ci];landedMass+=m[n];
    }
    void advance(const Pose& old,const Pose& p,double dt){
        step++;
        if(!replayIDs.empty()){
            while(replayCursor<replayIDs.size() && replaySteps[replayCursor]==step){
                int id=replayIDs[replayCursor++],ci=id/layers,k=id%layers;
                activate(ci%nx,ci/nx,k);
                surface[ci]-=dz;++excavated[ci];
            }
        }else if(mode!=0)wake(p);
        activeNodes.clear();
        for(size_t i=0;i<x.size();i++){body[i]={};torque[i]={};}
        for(size_t e=0;e<bonds.size();e++)bondStep(e,dt);
        for(size_t i=0;i<x.size();i++){
            Point& s=particles[i];if(s.state==3)continue;
            w[i]+=torque[i]*(dt/(.40*m[i]*std::pow(.43*h,2)));
            if(s.state==2)continue;
            double K=s.density>200?93000.:18000.;
            double pressure=maximum(0.,-K*(std::log(s.J)+s.alpha)/s.J);
            stencil(x[i],[&](int k,double W,V dw){
                Node& g=grid[k];
                if(g.step!=step){g=Node{};g.step=step;activeNodes.push_back(k);}
                g.mass+=m[i]*W;g.mom+=v[i]*(m[i]*W);
                const auto& d=s.dev;
                V stress{d[0]*dw.x+d[1]*dw.y+d[2]*dw.z,d[3]*dw.x+d[4]*dw.y+d[5]*dw.z,d[6]*dw.x+d[7]*dw.y+d[8]*dw.z};
                g.force+=(dw*pressure-stress)*(s.volume*s.J)+body[i]*W;
            });
        }
        for(int k:activeNodes){auto& g=grid[k];if(g.mass<1.e-10)continue;g.old=g.mom*(1/g.mass);g.mom=g.old+g.force*(dt/g.mass)+V{0,0,-9.81*dt};}
        for(size_t i=0;i<x.size();i++){
            Point& s=particles[i];if(s.state==3)continue;
            int ci=col(x[i]);double height=x[i].z-surface[ci];
            if(s.state==1){
                V pic{},delta{};std::array<double,9> L{};double localMass=0;
                stencil(x[i],[&](int k,double W,V grad){
                    const Node& g=grid[k];if(g.mass<1.e-10)return;
                    pic+=g.mom*W;delta+=(g.mom-g.old)*W;
                    double a[3]={g.mom.x,g.mom.y,g.mom.z},b[3]={grad.x,grad.y,grad.z};
                    for(int j=0;j<3;j++)for(int k=0;k<3;k++)L[j*3+k]+=a[j]*b[k];
                    localMass+=g.mass*W;
                });
                v[i]=(v[i]+delta)*.92+pic*.08;
                double div=L[0]+L[4]+L[8];s.J=clip(s.J*std::exp(clip(div*dt,-.12,.12)),s.density/555.,1.);
                double K=s.density>200?93000.:18000.,G=K*.42;
                double cap=s.density>200?3400.:570.,hard=s.density>200?24000.:7500.;
                poreWork+=s.volume*snow26::return_volume(s.J,K,cap,hard,std::log(555./s.density),std::log(s.J),s.alpha);
                double P=maximum(0.,-K*(std::log(s.J)+s.alpha)/s.J);
                double yield=(s.links>0?190.:42.)+.43*P;
                double norm=0;
                for(int j=0;j<3;j++)for(int k=0;k<3;k++){
                    s.dev[3*j+k]+=G*dt*(L[j*3+k]+L[k*3+j]-(j==k?2*div/3:0.));
                    norm+=s.dev[3*j+k]*s.dev[3*j+k];
                }
                double scale=minimum(1.,yield/maximum(1.e-10,std::sqrt(.5*norm)));
                for(auto& d:s.dev)d*=scale;
                if(height>.09 && (localMass/(dx*dx*dx)<.53*s.density||height>.21)){
                    s.state=2;s.wasFlying=true;
                }
            }else{
                double R=s.links>0?maximum(s.airR,.60*h):s.airR;
                double rho=s.links>0?maximum(170.,s.density):clip(190.+95.*std::log(1.+R/.001),190.,470.);
                // Porous irregular aggregate, spherical-equivalent projected-area model.
                V air{.24,.10,0};V relative=v[i]-air;double speed=mag(relative);
                double Re=maximum(1.e-5,2*R*speed/1.45e-5);
                double cd=24./Re*(1.+.15*std::pow(Re,.687))+.42/(1.+42500./std::pow(Re,1.16));
                double beta=3.*1.18*cd*1.32/(8.*rho*R);
                v[i]+=V{0,0,-9.81*dt}+body[i]*(dt/m[i]);
                v[i]=air+(v[i]-air)*(1./(1.+beta*speed*dt));
            }
            if(mode==1)ski(i,p,old,dt);
            x[i]+=v[i]*dt;
            ci=col(x[i]);height=x[i].z-surface[ci];peakZ=maximum(peakZ,height);
            const double radius=.40*dz;
            if(height<=radius){
                double before=dot(v[i],v[i]);x[i].z=surface[ci]+radius;
                if(v[i].z<0){
                    loadSupport(ci,-v[i].z*m[i]);
                    double vertical=-v[i].z,horizontal=std::hypot(v[i].x,v[i].y);
                    double f=maximum(0.,1.-.53*vertical/maximum(horizontal,1.e-9));
                    v[i].x*=f;v[i].y*=f;v[i].z=0;
                }
                groundLoss+=.5*m[i]*maximum(0.,before-dot(v[i],v[i]));
                if(s.state==2)s.state=1;
            }
            if(mode==1)separate(i,p);
            if(height<radius+.012&&mag(v[i])<.46&&mag(x[i]-p.o)>.92) s.quiet+=dt;
            else s.quiet=0;
            if(s.quiet>.055)settle(i,ci);
        }
        consolidate(dt);
        if(step%16==0)relaxDeposits();
        clock+=dt;
    }
};
extern "C" {
void* start(int nx,int ny,double x0,double y0,double h,double dz,int layers,double grid,const double* z,int ns,const double* st,const double* ww,int enabled){
    return new Engine(nx,ny,x0,y0,h,dz,layers,grid,z,ns,st,ww,enabled);
}
void advance(Engine* s,const Pose* poses,int count,double dt){for(int k=0;k<count;k++)s->advance(poses[k],poses[k+1],dt);}
int count(Engine* s){return int(s->x.size());}
void dump(Engine*s,double* surface,double* deposited,double* sink,double* srho,double* topRho,double* pos,double* vel,double* radius,double* mass,double* rho,double* alpha,int* id,int* state,int* links,int* hit,double* stats){
    std::copy(s->surface.begin(),s->surface.end(),surface);std::copy(s->depositMass.begin(),s->depositMass.end(),deposited);
    for(int ci=0;ci<s->nx*s->ny;ci++){
        sink[ci]=s->supportSink(ci);srho[ci]=Engine::supportRho*std::exp(s->supportAlpha[ci]);
        int layer=s->excavated[ci];int ix=ci%s->nx,iy=ci/s->nx;
        double xx=s->x0+ix*s->h,yy=s->y0+iy*s->h;
        double texture=.5+.24*std::sin(16*xx+7*yy+6*(layer+.5)*s->dz)+.20*std::sin(10*yy-4*xx);
        double residual=layer>=5?242.+25*texture:93.+25*texture+2*layer;
        if(layer>=s->layers)residual=srho[ci];
        topRho[ci]=s->depositVolume[ci]>1.e-10?s->depositMass[ci]/s->depositVolume[ci]:residual;
    }
    for(size_t i=0;i<s->x.size();i++){
        auto& p=s->particles[i];auto x=s->x[i],v=s->v[i];pos[3*i]=x.x;pos[3*i+1]=x.y;pos[3*i+2]=x.z;
        vel[3*i]=v.x;vel[3*i+1]=v.y;vel[3*i+2]=v.z;
        radius[i]=p.links>0?maximum(p.airR,.60*s->h):p.airR;
        mass[i]=s->m[i];rho[i]=p.density;alpha[i]=p.alpha;id[i]=p.source;state[i]=p.state;links[i]=p.links;hit[i]=p.directlyHit;
    }
    double result[]={s->cutMass,s->landedMass,s->externalWork,s->contactKinetic,s->contactImpulse.x,s->contactImpulse.y,s->contactImpulse.z,double(s->nContact),double(s->hitSources),double(s->bonds.size()),double(s->brokenCount),s->fracture,s->poreWork,s->plasticWork,s->peakZ,s->lowerMass,s->lostMass,s->groundLoss,s->reposeTravel,s->supportWork,s->maxSupportSink,double(s->projectedCount),s->maxPositionCorrection,s->projectionTravel,double(s->accessoryRows),s->accessoryWork};
    std::copy(std::begin(result),std::end(result),stats);
}
void accessory(Engine* s,int nx,int ny,int nz,double d,const double* o,const unsigned char* mask){
    s->accessory.configure(nx,ny,nz,d,{o[0],o[1],o[2]},mask);
}
void read_schedule(Engine* s,int* ids,int* steps){
    for(size_t i=0;i<s->particles.size();i++){ids[i]=s->particles[i].source;steps[i]=s->birthSteps[i];}
}
void prescribe_schedule(Engine* s,int n,const int* ids,const int* steps){
    s->replayIDs.assign(ids,ids+n);s->replaySteps.assign(steps,steps+n);
}
void finish(Engine* s){delete s;}
}
