#ifdef __CUDACC__
#define GPU_TABLE static __device__ __managed__
#else
#define GPU_TABLE static
#endif
// Coarse active-band MPM and resolved rigid ski contact, SI (m, kg, s).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include "storage.cuh"
namespace snow26 { HD inline double return_volume(double J,double K,double cap,double H,double limit,double logJ,double& alpha){
    const double ev=logJ+alpha;
    const double f=-K*ev-J*(cap+H*alpha);
    if(f<=0. || alpha>=limit)return 0.;
    const double da=std::min(f/(K+J*H),limit-alpha);
    alpha+=da;
    return -K*da*(ev+.5*da);
}
}

using std::sqrt;
HD static inline double maximum(double a,double b){return std::max(a,b);}
HD static inline double minimum(double a,double b){return std::min(a,b);}
HD static inline double clip(double a,double lo,double hi){return std::clamp(a,lo,hi);}
struct V { double x,y,z; };
HD inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
HD inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
HD inline V operator*(V a,double k){return {a.x*k,a.y*k,a.z*k};}
HD inline void operator+=(V& a,V b){a=a+b;}
HD inline void operator-=(V& a,V b){a=a-b;}
HD inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
HD inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
HD inline double mag(V a){return sqrt(dot(a,a));}
struct B {int a,b;double L,k,A,ft,gc,plastic=0,damage=0;V tang{},normal{};};
// Finite, pressure-formed snow/concrete patch. Input dimensions are SI.

HD inline void addV(V& dst,V v){add(dst.x,v.x);add(dst.y,v.y);add(dst.z,v.z);}

#include "distance.cuh"
// Exact separable squared-distance transform on the voxel grid (Felzenszwalb/Huttenlocher).
// The voxel mask is the union of the same closed boot and binding parts used in the image.

struct AccessoryField {
    int dims[3]={0,0,0};
    double pitch=0;
    V origin{};
    Buffer<float> field;
    HD int slot(int i,int j,int k)const{return (i*dims[1]+j)*dims[2]+k;}
    std::vector<float> distances(const unsigned char* mask,bool target)const{
        int cells=dims[0]*dims[1]*dims[2];
        std::vector<float> values(cells);
        for(int i=0;i<cells;i++)values[i]=(bool(mask[i])==target?0.f:1.e7f);
        int nmax=std::max({dims[0],dims[1],dims[2]});
        std::vector<int> sites(nmax);
        std::vector<double> edges(nmax+1),f(nmax);
        auto line=[&](int start,int stride,int n){
            for(int q=0;q<n;q++)f[q]=values[start+q*stride];
            int k=0;sites[0]=0;edges[0]=-1.e30;edges[1]=1.e30;
            for(int q=1;q<n;q++){
                double s;
                do {
                    int p=sites[k];s=(f[q]+q*q-f[p]-p*p)/(2.*(q-p));
                    if(s>edges[k])break;
                    k--;
                }while(k>=0);
                ++k;sites[k]=q;edges[k]=s;edges[k+1]=1.e30;
            }
            k=0;
            for(int q=0;q<n;q++){
                while(edges[k+1]<q)++k;
                int p=sites[k];values[start+q*stride]=float((q-p)*(q-p)+f[p]);
            }
        };
        for(int j=0;j<dims[1];j++)for(int k=0;k<dims[2];k++)line(slot(0,j,k),dims[1]*dims[2],dims[0]);
        for(int i=0;i<dims[0];i++)for(int k=0;k<dims[2];k++)line(slot(i,0,k),dims[2],dims[1]);
        for(int i=0;i<dims[0];i++)for(int j=0;j<dims[1];j++)line(slot(i,j,0),1,dims[2]);
        return values;
    }
    void configure(int ni,int nj,int nk,double d,V lo,const unsigned char* mask){
        dims[0]=ni;dims[1]=nj;dims[2]=nk;pitch=d;origin=lo;
        // Signed distance to the UNION inflated by the MPM quadrature radius.
        // A finite snow parcel cannot enter narrow gaps between boot, straps and deck.
#ifdef __CUDACC__
        buildDeviceDistance(field,mask,ni,nj,nk,d);
#else
        auto toOriginal=distances(mask,true);
        std::vector<unsigned char> expanded(toOriginal.size());
        const double support=.39*.024;
        for(size_t i=0;i<expanded.size();i++)
            expanded[i]=mask[i]||(std::sqrt(toOriginal[i])-.5)*d <= support+.75*d;
        auto outside=distances(expanded.data(),true),inside=distances(expanded.data(),false);
        field.resize(outside.size());
        for(size_t q=0;q<field.size();q++){
            double dist=expanded[q]?-(std::sqrt(inside[q])-.5)*d:(std::sqrt(outside[q])-.5)*d;
            field[q]=float(dist+support);
        }
#endif
    }
    HD bool sample(V q,double radius,double& gap,V& normal)const{
        if(field.empty())return false;
        V g=(q-origin)*(1./pitch);
        int i=int(std::floor(g.x)),j=int(std::floor(g.y)),k=int(std::floor(g.z));
        if(i<0||j<0||k<0||i+1>=dims[0]||j+1>=dims[1]||k+1>=dims[2])return false;
        double x=g.x-i,y=g.y-j,z=g.z-k;
        gap=0;normal={};
        for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
            double h=field[slot(i+a,j+b,k+c)],wx=a?x:1-x,wy=b?y:1-y,wz=c?z:1-z;
            gap+=wx*wy*wz*h;
            normal+=V{(a?1.:-1.)*wy*wz*h,(b?1.:-1.)*wx*wz*h,(c?1.:-1.)*wx*wy*h};
        }
        if(gap>radius)return false;
        double n=mag(normal);
        if(n>1.e-14)normal=normal*(1./n);
        else normal={0.,std::copysign(1.,q.y),0.};
        return true;
    }
};


HD static double random01(uint32_t h){
    h ^= h>>16; h*=0x21f0aaadu; h^=h>>15; h*=0x735a2d97u; h^=h>>15;
    return (h+.5)/4294967296.;
}
struct Pose {V o,a,b,c;};
struct Node {V old{},mom{},force{};double mass=0;int step=0;};
struct Point {
    int source,state=1, links=0, totalLinks=0;
    double density, volume, airR, J=1,alpha=0,quiet=0,launch=-1,lastHit=-1,gearHit=-10,gearQuiet=0;
    double dev[9]{};
    bool directlyHit=false, wasFlying=false, fractureFine=false,abraded=false;
    V carriedLocal{};double carrierConfirmed=0;
    double abrasionWork=0, abrasionTime=-1, lastSliding=-10, abrasionKinetic=0;
};
GPU_TABLE double edgePass[8][4]={{0.93,-6.153707083558544,0.8557254076483272,0.8559203615144483},{1.08,-3.5005105914424774,3.2334374161314194,7.175837151704292},{1.23,-1.3038029604503798,5.7948931438398805,8.789582553538263},{1.38,0.4504221670662551,8.39419348540039,7.673543094450242},{1.5299999999999998,1.8332369505655546,10.91813122507494,6.554139608549033},{1.6799999999999997,2.9520808718596627,13.307973579070747,3.8379263315943377},{1.8299999999999998,3.9327277879150686,15.5639962450328,1.0210506261091736},{1.98,4.878449571192654,17.75264983149558,0.19329653932800592}};
GPU_TABLE double wakePath[8][3]={{0.93,-6.153707083558544,0.8557254076483272},{1.08,-3.5005105914424774,3.2334374161314194},{1.23,-1.3038029604503798,5.7948931438398805},{1.38,0.4504221670662551,8.39419348540039},{1.5299999999999998,1.8332369505655546,10.91813122507494},{1.6799999999999997,2.9520808718596627,13.307973579070747},{1.8299999999999998,3.9327277879150686,15.5639962450328},{1.98,4.878449571192654,17.75264983149558}};
// Curl of a streamfunction in (across-slope y, height z + grade*x).
HD inline void air_at(double t,double x,double y,double h,double grade,double* out){
    h=std::max(0.,h);
    double layer=1.-std::exp(-h/.34);
    double down=.62+.48*layer+.16*std::sin(.74*x+1.2*t);
    double cross=1.85+3.25*layer+.48*std::sin(.48*x-.37*y+1.7*t);
    double vertical=0.;
    // Streamfunction and its y-derivative vanish at the surface.
    double e=std::exp(-h/.65), envelope=(1-e)*(1-e), derivative=2*e*(1-e)/.65;
    for(int i=0;i<3;i++){
        double k=.99+.51*i,l=2.1+.93*i;
        double phase=k*(y-(2.85+.81*i)*t)+.56*x+i*1.78, height=l*h-.83*t+i;
        double amp=.34/(1.+i);
        cross+=amp*std::sin(phase)*(derivative*std::sin(height)+envelope*l*std::cos(height));
        vertical-=amp*k*std::cos(phase)*envelope*std::sin(height);
    }
    // A sheet of decaying shear rolls convects from the loaded sidecut path.
    for(int j=0;j<8;j++){
        double age=t-wakePath[j][0]; if(age<=0||age>2.4)continue;
        double dy=y-wakePath[j][2]-3.9*age, dx=x-wakePath[j][1]-.75*age;
        double dz=h-(.42+.18*std::sin(double(j))), width=.53+.24*age;
        double psi=1.80*std::min(1.,age/.07)*std::exp(-age/.74-dx*dx/1.6-dy*dy/(2*width*width)-dz*dz/.72);
        cross+=psi*(derivative-envelope*2*dz/.72);
        vertical+=psi*envelope*dy/(width*width);
    }
// Counter-rotating wake pair from a travelling, loaded sidecut. A zero
// streamfunction at the bed enforces zero normal flux. Upward core flow has
// a compensating subsidence ring, with no buoyancy source. SI quantities.
for(int i=0;i<8;i++){
    double age=t-edgePass[i][0];
    if(age<=0 || age>2.8)continue;
    double width=.47+.35*age,h0=.48+.16*std::sin(i*.76);
    double dx=(x-edgePass[i][1]-.82*age)/(.75+.27*age);
    double u=(y-edgePass[i][2]-3.9*age)/width;
    double v=(h-h0)/(.67+.23*age);
    double strength=.40*edgePass[i][3]*std::min(1.,age/.10)*std::exp(-age/.92-.5*(u*u+v*v+dx*dx));
    double wall=1.-std::exp(-h/.23);
    double dWall=(1.-wall)/.23;
    cross-=strength*width*u*(dWall-wall*v/(.67+.23*age));
    vertical+=strength*wall*(1.-u*u);
}

    // Suppress slip at the rough snow boundary; leave the elevated shear
    // rolls active. The return flow already has zero normal flux at h=0.
    const double wall=1.-std::exp(-h/.105);
    down*=wall*wall;cross*=wall*wall;vertical*=wall;
    out[0]=down;out[1]=cross;out[2]=vertical-grade*down;
}

struct Engine {
    AccessoryField accessory,attachments; int accessoryRows=0,roughRows=0; double accessoryWork=0,roughWork=0;
    int nx,ny,layers,frame=0,step=0, nContact=0, hitSources=0;
    double x0,y0,h,dz,dx; int gx,gy,gz=89;
    double minz=-1.2,grade=0.,windFactor=1.;
    Buffer<V> wakeSamples;
    Buffer<double> rockerTable,thicknessTable;
    Buffer<long long> keys; Buffer<int> ceilingCells;
    struct Landing {int i,cell;}; Buffer<Landing> landing; struct WakeCandidate {int cell; double z;}; Buffer<WakeCandidate> wakeCandidates;
    Buffer<double> ceiling;
    Buffer<double> initial, surface, depositMass, supportAlpha, supportPressure, depositVolume;
    Buffer<int> supportCells,birthSteps,replayIDs,replaySteps;
    size_t replayCursor=0;
    double gearExport=0,exportPX=0,exportPY=0,exportPZ=0;
    double supportWork=0, maxSupportSink=0, projectionTravel=0, maxPositionCorrection=0;
    int projectedCount=0; double carriedMass=0, recutMassDistance=0;
    static constexpr double supportThickness=.065, supportRho=260.;
    Buffer<int> excavated, index, activeNodes;
    Buffer<V> x,v,w,rest,body,torque;
    Buffer<double> m;
    Buffer<Point> particles;
    Buffer<Node> grid;
    Buffer<B> bonds;
    Buffer<V> bondForce,bondTorque;
    Buffer<double> stations,widths;
    double fracture=0,plasticWork=0,visc=0,firstBreak=-1,clock=0,externalWork=0;
    double contactKinetic=0,cutMass=0,landedMass=0,poreWork=0,peakZ=0,groundLoss=0;
    double lowerMass=0,lostMass=0;
    V contactImpulse{};
    int brokenCount=0;
    int mode;
    int depositI0=100000,depositI1=0,depositJ0=100000,depositJ1=0;
    double reposeTravel=0;
    Engine(int nx_,int ny_,double x0_,double y0_,double h_,double dz_,int layers_,double dx_,const double* heights,int ns,const double* st,const double* widths_,int on):
        nx(nx_),ny(ny_),layers(layers_),x0(x0_),y0(y0_),h(h_),dz(dz_),dx(dx_),
        gx(int(nx*h/dx)+5),gy(int(ny*h/dx)+5),gz(int(std::ceil(89*.055/dx))),
        ceiling(nx*ny,1.e10),initial(heights,heights+nx*ny),surface(heights,heights+nx*ny),depositMass(nx*ny),
        supportAlpha(nx*ny),supportPressure(nx*ny),depositVolume(nx*ny),excavated(nx*ny),index(nx*ny*layers,-1),
        stations(st,st+ns),widths(widths_,widths_+ns),mode(on){}
    HD int cell(int i,int j)const{return j*nx+i;}
    HD int col(V q)const{
        int i=std::clamp(int(std::floor((q.x-x0)/h+.5)),0,nx-1);
        int j=std::clamp(int(std::floor((q.y-y0)/h+.5)),0,ny-1);
        return cell(i,j);
    }
    HD double width(double u)const{
        int lo=0, hi=stations.size(); while(lo<hi){int mid=(lo+hi)/2;if(stations[mid]<=u)lo=mid+1;else hi=mid;}
        int k=std::clamp(lo-1,0,stations.size()-2);
        double q=clip((u-stations[k])/(stations[k+1]-stations[k]),0,1);
        return widths[k]*(1-q)+widths[k+1]*q;
    }
    HD double profile(double u,const Buffer<double>& table)const{
        double g=clip((u-stations.front())/(stations.back()-stations.front()),0.,1.)*(table.size()-1);
        int k=std::min(int(g),int(table.size())-2);double q=g-k;
        return (1-q)*table[k]+q*table[k+1];
    }
    HD double rocker(double u)const{return profile(u,rockerTable);}
    HD double rockSlope(double u)const{return (rocker(u+.0001)-rocker(u-.0001))/.0002;}
    HD double thick(double u)const{return profile(u,thicknessTable);}
    HD V airVelocity(V p,double bed)const{
        double u[3];air_at(clock,p.x,p.y,p.z-bed,grade,u);return V{u[0],u[1],u[2]}*windFactor;
    }
    HD static V world(const Pose& p,V loc){return p.o+p.a*loc.x+p.b*loc.y+p.c*loc.z;}
    HD static V local(const Pose& p,V q){V d=q-p.o;return {dot(d,p.a),dot(d,p.b),dot(d,p.c)};}
    HD void activate(int i,int j,int k){
        int ci=cell(i,j),id=ci*layers+k;
        int n=int(x.size());
        double xx=x0+(i+.66*(random01(id*13+1)-.5))*h;
        double yy=y0+(j+.66*(random01(id*13+2)-.5))*h;
        double depth=(k+.5+.46*(random01(id*13+3)-.5))*dz;
        V pt{xx,yy,initial[ci]-depth-supportSink(ci)};
        double texture=.5+.24*std::sin(16*xx+7*yy+6*depth)+.20*std::sin(10*yy-4*xx)+.06*(2*random01(id)-1);
        double rho=(k>=8?242.+25*texture:93.+25*texture+2*k);
        double vol=h*h*dz,mass=rho*vol;
        Point p{};p.source=id;p.density=rho;p.volume=vol;
        p.airR=.00024*std::pow(53.,.52*texture+.48*random01(id*37+8));
        x.push_back(pt);rest.push_back(pt);v.push_back({});w.push_back({});m.push_back(mass);
        particles.push_back(p);body.push_back({});torque.push_back({});
        index[id]=n;birthSteps.push_back(step);cutMass+=mass;if(k>=8)lowerMass+=mass;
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
    HD double supportSink(int ci)const{return supportThickness*(1-std::exp(-supportAlpha[ci]));}
    HD void loadSupport(int ci,double impulse){
        // Effective compressive stress filtered over the local porous contact time.
        // Use the same basal impulse that changes the material point momentum.
        if(impulse<=0)return;
        
        double value=impulse/(h*h*.009);
#ifdef __CUDA_ARCH__
        double old=atomicAdd(supportPressure.ptr+ci,value);
#else
        double old=supportPressure[ci];supportPressure[ci]+=value;
#endif
        if(old==0)supportCells.ptr[next_index(supportCells.n)]=ci;
    }
    HD void consolidate(double dt){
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
    HD double receivingHeight(int ci)const{
        return ceiling[ci];  // Avalanche flux constrains slope after landing.
    }
    HD double bedAt(V p,V* direction=nullptr)const{
        double u=clip((p.x-x0)/h,0.,nx-1.000001),v=clip((p.y-y0)/h,0.,ny-1.000001);
        int i=int(u),j=int(v);u-=i;v-=j;
        int ci=cell(i,j);double a=surface[ci],b=surface[ci+1],c=surface[ci+nx],d=surface[ci+nx+1];
        if(direction){
            double sx=((1-v)*(b-a)+v*(d-c))/h,sy=((1-u)*(c-a)+u*(d-b))/h;
            *direction=V{-sx,-sy,1.};*direction=*direction*(1./mag(*direction));
        }
        return (1-v)*((1-u)*a+u*b)+v*((1-u)*c+u*d);
    }
    HD void remobilizeDeposits(){
        // Loose bed is stored as volume+mass. If the exit traverse meets an
        // existing ridge, sweep the intersected volume to nearby available bed.
        for(int ci:ceilingCells){
            double excess=minimum(depositVolume[ci],maximum(0.,surface[ci]-ceiling[ci])*h*h);
            if(excess<1.e-13)continue;
            double rho=depositMass[ci]/depositVolume[ci];
            int ix=ci%nx,iy=ci/nx;
            for(int r=1;excess>1.e-13&&r<=14;r++){
                int dest=-1;double cost=1.e10;
                for(int j=-r;j<=r;j++)for(int i=-r;i<=r;i++){
                    if(std::max(std::abs(i),std::abs(j))!=r)continue;
                    int k=cell(std::clamp(ix+i,0,nx-1),std::clamp(iy+j,0,ny-1));
                    if(receivingHeight(k)-surface[k]<.001)continue;
                    if(surface[k]<cost){dest=k;cost=surface[k];}
                }
                if(dest<0)continue;
                double amount=minimum(excess,maximum(0.,receivingHeight(dest)-surface[dest])*h*h);
                surface[ci]-=amount/(h*h);surface[dest]+=amount/(h*h);
                depositMass[ci]-=rho*amount;depositMass[dest]+=rho*amount;
                depositVolume[ci]-=amount;depositVolume[dest]+=amount;excess-=amount;
                recutMassDistance+=rho*amount*h*std::hypot(dest%nx-ix,dest/nx-iy);
                depositI0=std::min(depositI0,dest%nx);depositI1=std::max(depositI1,dest%nx);
                depositJ0=std::min(depositJ0,dest/nx);depositJ1=std::max(depositJ1,dest/nx);
            }
        }
    }
    HD void bondStep(size_t e,double dt){
        B& b=bonds[e]; auto& pa=particles[b.a];auto& pb=particles[b.b];
        if(b.damage>=1||pa.state>=3||pb.state>=3)return;
        const double cap0=680.,capH=9700.,initialAlpha=0.,maxplastic=.39,ks=.32,gamma=.20;
        double E=0;
        // Original terminal Demo 3 damage/compaction law, including history and torque.
        auto integrate=[&](){
int a=b.a,j=b.b;V dx=x[j]-x[a];double l=mag(dx);if(b.damage>=1 && l>=b.L*(1+b.plastic))return;V n=dx*(1./l);
    double normalRate=dot(v[j]-v[a],n);
    V rel=v[j]-v[a]-cross(w[j]+w[a],n)*(.5*l);
    V slip=rel-n*dot(rel,n);
    V twist=cross(b.normal,n);
    b.tang+=cross(twist,b.tang);b.tang-=n*dot(b.tang,n);b.normal=n;b.tang+=slip*dt;
    double elong=l-b.L*(1+b.plastic), critical=(cap0+capH*(initialAlpha-3*b.plastic))*b.A;
    if(elong< -critical/b.k && b.plastic> -maxplastic){
       double dp=minimum(b.plastic+maxplastic,(-elong-critical/b.k)/(b.L+3*capH*b.A/b.k));
       b.plastic-=dp;add(plasticWork,(critical+1.5*capH*b.A*dp)*b.L*dp);elong+=dp*b.L;
    }
    double tension=maximum(0.,elong),compression=-minimum(0.,elong)*b.k;
    double strength=b.ft*b.A, onset=strength/b.k, end=maximum(1.03*onset,2*b.gc/b.ft);
    double delta=sqrt(tension*tension+ks*dot(b.tang,b.tang));
    if(delta>onset && b.damage<1){
      double d=clip(end*(delta-onset)/(delta*(end-onset)),b.damage,1.);
      if(d>b.damage){
        // Exact area under the linear loading/unloading envelope (work per failed bond).
        auto dissipated=[&](double D){double ratio=onset*end/(end-D*(end-onset));return .5*strength*end*(ratio-onset)/(end-onset);};
        add(fracture,dissipated(d)-dissipated(b.damage));if(d>=1 && b.damage<1)next_index(brokenCount); b.damage=d;
        
        if(d==1){
#ifdef __CUDA_ARCH__
            atomicCAS(reinterpret_cast<unsigned long long*>(&firstBreak),__double_as_longlong(-1.),__double_as_longlong(clock));
#else
            if(firstBreak<0)firstBreak=clock;
#endif
        }
      }
    }
    double live=1-b.damage, kt=b.k*ks*live;
    double damping=2*gamma*sqrt(b.k*m[a]*m[j]/(m[a]+m[j]))*(elong<0?1:live);
    V tangent=b.tang*kt;
    V f=n*(b.k*(elong<0?elong:elong*live)+damping*normalRate)+tangent;
    add(visc,dt*damping*normalRate*normalRate);
    bondForce[e]=f;bondTorque[e]=cross(n,f)*(.5*l);
    E+=.5*b.k*(minimum(0.,elong)*minimum(0.,elong)+live*tension*tension)+.5*kt*dot(b.tang,b.tang);
        };
        integrate();
        if(b.damage>=1){
            
            // A subset of failed neck networks leaves a bundle of small irregular
            // grains represented by its existing parcel; the parent mass is retained.
            for(int endpoint=0;endpoint<2;endpoint++){auto* s=endpoint?&pb:&pa;if(next_index(s->links,-1)==1 && s->totalLinks>0 && !s->fractureFine
                    && random01(uint32_t(s->source)*14953u+55u)<.18){
                s->fractureFine=true;s->airR=.00007*std::pow(.00024/.00007,random01(uint32_t(s->source)*9539u+87u));
            }
        }
        }
        V f=bondForce[e];addV(body[b.a],f);addV(body[b.b],f*(-1));
        addV(torque[b.a],bondTorque[e]);addV(torque[b.b],bondTorque[e]);
    }
    template<typename Visitor> HD void stencil(V p,Visitor visit){
        auto coord=[&](double q,double origin){return (q-origin)/dx+1.;};
        double g[3]={coord(p.x,x0),coord(p.y,y0),coord(p.z+grade*p.x,minz)};
        int ix=int(std::floor(g[0])),iy=int(std::floor(g[1])),iz=int(std::floor(g[2]));
        if(ix<0||iy<0||iz<0||ix+1>=gx||iy+1>=gy||iz+1>=gz)return;
        double frac[3]={g[0]-ix,g[1]-iy,g[2]-iz};
        for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
            double wx=a?frac[0]:1-frac[0],wy=b?frac[1]:1-frac[1],wz=c?frac[2]:1-frac[2];
            long long ni=((static_cast<long long>(ix+a)*gy+(iy+b))*gz+iz+c);
            double gz=(c?1.:-1.)*wx*wy/dx;
            visit(ni,wx*wy*wz,V{(a?1.:-1.)*wy*wz/dx+grade*gz,(b?1.:-1.)*wx*wz/dx,gz});
        }
    }
    HD bool boardSurface(V pos,const Pose& p,double grain,V& near,V& nw,double& dist)const{
        V q=local(p,pos);
        if(std::abs(q.x)>stations.back()+grain||std::abs(q.y)>.155+grain||q.z<-.03||q.z>.16)return false;
        double u=clip(q.x,stations.front(),stations.back()),y=clip(q.y,-width(u),width(u)),z=clip(q.z,rocker(u),rocker(u)+thick(u));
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
    HD bool closest(V pos,const Pose& p,double radius,V& location,V& normal,double& gap,bool* bootHit=nullptr)const{
        bool board=boardSurface(pos,p,radius,location,normal,gap);
        V q=local(p,pos),n;double d;
        bool boot=accessory.sample(q,radius,d,n);
        if(boot && (!board||d<gap)){
            gap=d;location=q-n*d;normal=p.a*n.x+p.b*n.y+p.c*n.z;
            if(bootHit)*bootHit=(q.z>rocker(q.x)+thick(q.x)+.012 || std::abs(q.y)>width(q.x)+.010);
            return true;
        }
        if(bootHit)*bootHit=false;
        return board;
    }
    HD void separate(int n,const Pose& p){
        // End-of-step geometric constraint. No artificial launch or restitution.
        // The velocities come from the impulse projection; this removes only residual overlap.
        const double radius=.39*dz;
        for(int j=0;j<12;j++){
            V closestPoint,nw;double gap;
            if(!closest(x[n],p,radius,closestPoint,nw,gap)||gap>=radius-.00002)return;
            double correction=radius-gap+.00002;
            x[n]+=nw*correction;particles[n].lastHit=clock;particles[n].gearHit=clock;next_index(projectedCount);add(projectionTravel,m[n]*correction);
            peak(maxPositionCorrection,correction);
        }
    }
    HD void ski(int n,const Pose& p,const Pose& old,double dt){
        const double grain=.39*dz;V near,nw;double dist;
        bool bootHit=false;
        if(!closest(x[n],p,grain,near,nw,dist,&bootHit))return;
        V U=(world(p,near)-world(old,near))*(1/dt);
        V rel=v[n]-U; double vn=dot(rel,nw);
        // Demo 1 unilateral normal projection, Coulomb tangential projection;
        // finite penetration bias prevents sheet tunnelling without prescribing lift.
        double change=maximum(0.,-vn);
        if(change<=0)return;
        particles[n].lastHit=clock;particles[n].gearHit=clock;
        V tangent=rel-nw*vn;double speed=mag(tangent);
        double friction=bootHit?.135:.045;
        V dv=nw*change-tangent*(minimum(friction*change,speed)/maximum(speed,1.e-12));
        if(!bootHit && near.z<rocker(near.x)+thick(near.x)+.009 && particles[n].source%layers<2){
            double jt=minimum(friction*change,speed);
            particles[n].abrasionWork+=m[n]*jt*maximum(0.,speed-.5*jt);
            if(jt>1.e-6)particles[n].lastSliding=clock;
        }
        // The rough exterior includes sidewalls and the bindings. Use a separate
        // boot-only field for component work attribution, with no change to friction.
        if(bootHit){next_index(roughRows);add(roughWork,m[n]*dot(U,dv));}
        V attachmentNormal;double attachmentGap;
        if(attachments.sample(local(p,x[n]),grain,attachmentGap,attachmentNormal) && attachmentGap<=dist+.0015){
            next_index(accessoryRows);add(accessoryWork,m[n]*dot(U,dv));
        }
        add(externalWork,m[n]*dot(U,dv));add(contactKinetic,m[n]*(dot(v[n],dv)+.5*dot(dv,dv)));
        addV(contactImpulse,dv*m[n]);v[n]+=dv;next_index(nContact);
        if(!particles[n].directlyHit){particles[n].directlyHit=true;next_index(hitSources);}
    }
    HD bool dustCandidate(const Point& s)const{
        return s.source%layers<2 && s.links==0 && !s.wasFlying &&
            random01(uint32_t(s.source)*7717u+297u)<.11;
    }
    HD void releaseSlidingFines(int i,const Pose& pose){
        Point& s=particles[i];
        if(s.state!=1||s.abraded||!dustCandidate(s)||s.abrasionWork<.18*m[i]
            ||clock-s.lastSliding>.35||clock-s.lastSliding<.003)return;
        V q=local(pose,x[i]);double widthHere=width(q.x);
        bool edgeExit=std::abs(q.y)>widthHere-.006 || q.x<-.64;
        if(!edgeExit || q.x< -1.7 || q.x>.73 || std::abs(q.y)>.50)return;
        V point,normal;double gap;
        if(closest(x[i],pose,.012,point,normal,gap))return;
        V bedNormal;double zbed=bedAt(x[i],&bedNormal);
        double height=x[i].z-zbed;if(height<.003||height>.060)return;
        // Unloading of a sheared surface neck. A small part of the measured local
        // sliding dissipation is retained as granular fluctuation energy. The bed
        // supplies the reaction; the transfer cannot exceed the parcel's work budget.
        double energy=minimum(.18*s.abrasionWork,.85*m[i]);
        double vn=dot(v[i],bedNormal);
        double outgoing=std::sqrt(maximum(0.,vn)*maximum(0.,vn)+2*energy/m[i]);
        s.abrasionKinetic=.5*m[i]*(outgoing*outgoing-vn*vn);
        v[i]+=bedNormal*(outgoing-vn);
        s.abraded=true;s.abrasionTime=clock;s.airR=.00016+.00018*random01(uint32_t(s.source)*3053u+7u);
        s.state=2;s.wasFlying=true;s.launch=clock;
    }
    // Flux follows the steepest downhill direction on the eight triangular
    // facets. A facet can discharge to two neighbours between grid axes.
    HD void relaxDeposits(){
        if(depositI1<depositI0)return;
        const int il=std::max(1,depositI0-2),ih=std::min(nx-2,depositI1+2);
        const int jl=std::max(1,depositJ0-2),jh=std::min(ny-2,depositJ1+2);
        const int ex[]={1,1,0,-1,-1,-1,0,1}, ey[]={0,1,1,1,0,-1,-1,-1};
        const double repose=.6745;
        bool reverse=(step/16)%2;
        for(int jj=jl;jj<=jh;jj++)for(int ii=il;ii<=ih;ii++){
            int i=reverse?ih+il-ii:ii,j=reverse?jh+jl-jj:jj,a=cell(i,j);
            double volume=depositVolume[a];if(volume<1.e-12)continue;
            double steep=repose,frac=0.;int b=-1,c=-1;
            for(int k=0;k<8;k++){
                int l=(k+1)%8,ax=ex[k],ay=ey[k],bx=ex[l],by=ey[l];
                int n=cell(i+ax,j+ay),m=cell(i+bx,j+by);
                double da=(surface[a]-surface[n])/h,db=(surface[a]-surface[m])/h;
                // Successive integer spokes have determinant +1.
                double gx=da*by-db*ay,gy=ax*db-bx*da;
                double u=gx*by-gy*bx,v=ax*gy-ay*gx;
                double slope=da/std::hypot(double(ax),double(ay));
                if(slope>steep){steep=slope;b=n;c=n;frac=0;}
                if(u<=0.||v<=0.||da<=0.||db<=0.)continue;
                slope=std::hypot(gx,gy);
                if(slope>steep){steep=slope;b=n;c=m;frac=v/(u+v);}
            }
            if(b<0)continue;
            double transfer=minimum(volume,.22*h*h*h*(steep-repose));
            double rho=depositMass[a]/volume;
            auto move=[&](int dest,double amount){
                amount=minimum(amount,maximum(0.,ceiling[dest]-surface[dest])*h*h);
                if(amount<=0)return;
                double dm=amount*rho;
                surface[a]-=amount/(h*h);surface[dest]+=amount/(h*h);
                depositVolume[a]-=amount;depositVolume[dest]+=amount;
                depositMass[a]-=dm;depositMass[dest]+=dm;
                int di=dest%nx,dj=dest/nx;
                reposeTravel+=dm*h*std::hypot(double(di-i),double(dj-j));
                depositI0=std::min(depositI0,di);depositI1=std::max(depositI1,di);
                depositJ0=std::min(depositJ0,dj);depositJ1=std::max(depositJ1,dj);
            };
            move(b,transfer*(1-frac));move(c,transfer*frac);
        }
    }

    HD void settle(int n,int ci){
        auto& p=particles[n];p.state=3;
        // Spread one parcel over a compact tent on the height field; densities
        // account for substrate consolidation versus loose redeposition.
        double rho=p.wasFlying?maximum(110.,p.density*1.10):p.density*std::exp(p.alpha);
        double depositedVolume=m[n]/rho;
        int ix=ci%nx,iy=ci/nx;
        depositI0=std::min(depositI0,ix-1);depositI1=std::max(depositI1,ix+1);
        depositJ0=std::min(depositJ0,iy-1);depositJ1=std::max(depositJ1,iy+1);
        if(ix==0||iy==0||ix==nx-1||iy==ny-1)lostMass+=m[n];
        double remaining=depositedVolume;
        auto place=[&](int i,int j,double request){
            int k=cell(std::clamp(i,0,nx-1),std::clamp(j,0,ny-1));
            double capacity=maximum(0.,receivingHeight(k)-surface[k])*h*h;
            double amount=minimum(remaining,minimum(request,capacity));
            if(amount<=0)return;
            surface[k]+=amount/(h*h);depositMass[k]+=amount*rho;depositVolume[k]+=amount;
            remaining-=amount;
            depositI0=std::min(depositI0,k%nx);depositI1=std::max(depositI1,k%nx);
            depositJ0=std::min(depositJ0,k/nx);depositJ1=std::max(depositJ1,k/nx);
        };
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            auto tsc=[](double q){q=std::abs(q);return q<.5?.75-q*q:.5*std::pow(maximum(0.,1.5-q),2);};
            double weight=tsc(i-((x[n].x-x0)/h-ix))*tsc(j-((x[n].y-y0)/h-iy));
            place(ix+i,iy+j,weight*depositedVolume);
        }
        // If a moving board restricts a cell's vertical capacity, discharge the
        // remaining loose snow to the adjacent free bed without losing solid mass.
        for(int radius=1;remaining>1.e-15 && radius<=24;radius++){
            for(int j=-radius;j<=radius && remaining>1.e-15;j++)for(int i=-radius;i<=radius && remaining>1.e-15;i++)
                if(std::max(std::abs(i),std::abs(j))==radius)place(ix+i,iy+j,remaining);
        }
        v[n]={};w[n]={};x[n].z=surface[ci];landedMass+=m[n];
    }
// One kernel boundary between each pair of stages. Geometry/bonds are born in
// original source order. Grid scatter and gather use independent particle lanes.
HD int slot(long long key,bool create){
    unsigned long long bits=static_cast<unsigned long long>(key);
    bits^=bits>>30;bits*=0xbf58476d1ce4e5b9ULL;bits^=bits>>27;
    const unsigned mask=keys.size()-1;
    for(unsigned i=unsigned(bits)&mask;;i=(i+1)&mask){
        long long prior;
#ifdef __CUDA_ARCH__
        prior=create ? static_cast<long long>(atomicCAS(
            reinterpret_cast<unsigned long long*>(keys.ptr+i),~0ULL,
            static_cast<unsigned long long>(key))) : keys[i];
#else
        prior=keys[i];if(create && prior==-1)keys[i]=key;
#endif
        if(prior==key)return i;
        if(prior==-1){
            if(!create)return -1;
            activeNodes.ptr[next_index(activeNodes.n)]=i;
            return i;
        }
    }
}
HD void forces(int i,double dt){
    Point& s=particles[i];if(s.state>=3)return;
    w[i]+=torque[i]*(dt/(.40*m[i]*std::pow(.43*h,2)));
    if(s.state==2)return;
    double K=s.density>200?93000.:18000.;
    double pressure=maximum(0.,-K*(std::log(s.J)+s.alpha)/s.J);
    stencil(x[i],[&](long long key,double W,V dw){
        Node& g=grid[slot(key,true)];
        const auto& d=s.dev;
        V stress{d[0]*dw.x+d[1]*dw.y+d[2]*dw.z,d[3]*dw.x+d[4]*dw.y+d[5]*dw.z,d[6]*dw.x+d[7]*dw.y+d[8]*dw.z};
        add(g.mass,m[i]*W);addV(g.mom,v[i]*(m[i]*W));
        addV(g.force,(dw*pressure-stress)*(s.volume*s.J)+body[i]*W);
    });
}
HD bool refreshWake()const{return ((step+1)%2==1) && (mode==1 || replayIDs.empty());}
HD void clearCeiling(int lane,int stride){
    if(refreshWake())for(int j=lane;j<ceilingCells.n;j+=stride)ceiling[ceilingCells[j]]=1.e10;
}
HD void resetStep(){
    if(refreshWake())ceilingCells.clear();
    activeNodes.clear();landing.clear();
}
HD void sampleWake(int k,const Pose& pose){
    if(!refreshWake() || pose.o.y>=24.)return;
    V point=world(pose,wakeSamples[k]);
    int ix=int(std::round((point.x-x0)/h)),iy=int(std::round((point.y-y0)/h));
    wakeCandidates[k]={-1,0};
    if(ix<2 || ix>=nx-2 || iy<2 || iy>=ny-2 || point.z>initial[cell(ix,iy)]+.65)return;
    double bottom=point.z-.010;
    bool excavate=false;
    for(int j=iy-1;j<=iy+1;j++)for(int i=ix-1;i<=ix+1;i++){
        int ci=cell(i,j);
        double old=takeMin(ceiling[ci],bottom);
        if(old>1.e9)ceilingCells.ptr[next_index(ceilingCells.n)]=ci;
        if(initial[ci]-supportSink(ci)-bottom>excavated[ci]*dz)excavate=true;
    }
    if(excavate)wakeCandidates[k]={cell(ix,iy),point.z};
}
HD void beginStep(const Pose& p){
    ++step;
    if(!replayIDs.empty()){
        while(replayCursor<size_t(replayIDs.size()) && replaySteps[replayCursor]==step){
            int id=replayIDs[replayCursor++],ci=id/layers;
            activate(ci%nx,ci/nx,id%layers);
            surface[ci]-=dz;++excavated[ci];
        }
    }
    if(step%2==0 || (mode!=1 && !replayIDs.empty()) || p.o.y>=24.)return;
    // Preserve source/bond birth order after parallel swept-surface sampling.
    if(replayIDs.empty())for(auto candidate:wakeCandidates){
        if(candidate.cell<0)continue;
        int ix=candidate.cell%nx,iy=candidate.cell/nx;
        for(int j=iy-1;j<=iy+1;j++)for(int i=ix-1;i<=ix+1;i++){
            int ci=cell(i,j);
            int n=std::clamp(int(std::ceil((initial[ci]-supportSink(ci)-candidate.z+.010)/dz)),0,layers);
            for(int k=excavated[ci];k<n;k++){
                activate(i,j,k);surface[ci]-=dz;++excavated[ci];
            }
        }
    }
    if(mode==1)remobilizeDeposits();
}
HD void requestLanding(int i,int ci){
    // All particles read the same bed during gather. Commit receiving-cell
    // capacities after gather, so two particles never claim the same volume.
    particles[i].state=3;
    landing.ptr[next_index(landing.n)]={i,ci};
}
HD void finishStep(double dt){
    for(auto entry:landing)settle(entry.i,entry.cell);
    consolidate(dt);
    if(step%16==0)relaxDeposits();
    clock+=dt;
}

    HD void integrate(int i,const Pose& old,const Pose& p,double dt){
        Point& s=particles[i];
            if(s.state==5){V dest=world(p,s.carriedLocal);v[i]=(dest-x[i])*(1./dt);x[i]=dest;return;}
            if(s.state>=3)return;
            int ci=col(x[i]);double height=x[i].z-bedAt(x[i]);
            if(s.state==1){
                V pic{},delta{};double L[9]{};double localMass=0;
                stencil(x[i],[&](long long k,double W,V grad){
                    int nid=slot(k,false);if(nid<0)return;const Node& g=grid[nid];if(g.mass<1.e-10)return;
                    pic+=g.mom*W;delta+=(g.mom-g.old)*W;
                    double a[3]={g.mom.x,g.mom.y,g.mom.z},b[3]={grad.x,grad.y,grad.z};
                    for(int j=0;j<3;j++)for(int k=0;k<3;k++)L[j*3+k]+=a[j]*b[k];
                    localMass+=g.mass*W;
                });
                v[i]=(v[i]+delta)*.92+pic*.08;
                double div=L[0]+L[4]+L[8];s.J=clip(s.J*std::exp(clip(div*dt,-.12,.12)),s.density/555.,1.);
                double K=s.density>200?93000.:18000.,G=K*.42;
                double cap=s.density>200?3400.:570.,hard=s.density>200?24000.:7500.;
                add(poreWork,s.volume*snow26::return_volume(s.J,K,cap,hard,std::log(555./s.density),std::log(s.J),s.alpha));
                double P=maximum(0.,-K*(std::log(s.J)+s.alpha)/s.J);
                double yield=(s.links>0?190.:42.)+.43*P;
                double norm=0;
                for(int j=0;j<3;j++)for(int k=0;k<3;k++){
                    s.dev[3*j+k]+=G*dt*(L[j*3+k]+L[k*3+j]-(j==k?2*div/3:0.));
                    norm+=s.dev[3*j+k]*s.dev[3*j+k];
                }
                double scale=minimum(1.,yield/maximum(1.e-10,std::sqrt(.5*norm)));
                for(auto& d:s.dev)d*=scale;
                if(height>.09 && clock-s.gearHit>.014 && (localMass/(dx*dx*dx)<.53*s.density||height>.21)){
                    s.state=2;s.wasFlying=true;s.launch=clock;
                }
            }else{
                double R=s.links>0?maximum(s.airR,.60*h):s.airR;
                double rho=s.links>0?maximum(170.,s.density):((s.fractureFine||s.abraded)?520.:clip(190.+95.*std::log(1.+R/.001),190.,470.));
                // Porous irregular aggregate, spherical-equivalent projected-area model.
                V air=airVelocity(x[i],x[i].z-height);V relative=v[i]-air;double speed=mag(relative);
                double Re=maximum(1.e-5,2*R*speed/1.45e-5);
                double cd=24./Re*(1.+.15*std::pow(Re,.687))+.42/(1.+42500./std::pow(Re,1.16));
                double beta=3.*1.18*cd*1.32/(8.*rho*R);
                v[i]+=V{0,0,-9.81*dt}+body[i]*(dt/m[i]);
                v[i]=air+(v[i]-air)*(1./(1.+beta*speed*dt));
            }
            if(mode==1){ski(i,p,old,dt);releaseSlidingFines(i,p);}
            x[i]+=v[i]*dt;
            if(s.state==2 && s.links==0 && (x[i].x<x0 || x[i].x>x0+(nx-1)*h || x[i].y<y0 || x[i].y>y0+(ny-1)*h)){
                    s.state=6;return;
                }
                ci=col(x[i]);V bedNormal;double bed=bedAt(x[i],&bedNormal);height=x[i].z-bed;peak(peakZ,height);
            // When deposited volume overtakes a resting/dense parcel it is buried,
            // not lifted onto the summit of a newly represented pile.
            if(height<-.25*h && depositVolume[ci]>h*h*.30*dz){
                s.lastHit=clock;requestLanding(i,ci);return;
            }
            const double radius=(s.state==2 && s.links==0 && s.airR<.0012)?s.airR:.40*dz;
            if(height<radius+.006){
                // Inelastic ploughing into porous bed: accelerated snow must clear a
                // frontal area, transferring tangential momentum to supported grains.
                // Drag varies quadratically with slip speed and vanishes away from bed.
                double engagement=clip((radius+.006-height)/(.006+radius),0.,1.);
                double equivalent=std::cbrt(.75*s.volume/3.141592653589793);
                double area=3.141592653589793*equivalent*equivalent;
                double inverseLength=.58*130.*area/m[i];
                V normal{grade,0,1};normal=normal*(1./mag(normal));
                double vn=dot(v[i],normal);V tang=v[i]-normal*vn;
                V before=v[i];
                v[i]=normal*vn+tang*(1./(1.+engagement*inverseLength*mag(tang)*dt));
                add(groundLoss,.5*m[i]*maximum(0.,dot(before,before)-dot(v[i],v[i])));
                s.lastHit=clock;
            }
            // Dry porous snow traps unbonded fines when their trajectory
            // actually meets surface asperities and the gear has passed.
            if(s.state==2 && s.links==0 && s.airR<.0012 && clock-s.gearHit>.065 &&
               height*bedNormal.z<=.003+s.airR && dot(v[i],bedNormal)<0.){
                add(groundLoss,.5*m[i]*dot(v[i],v[i]));s.lastHit=clock;requestLanding(i,ci);return;
            }
            if(height<=radius){
                double before=dot(v[i],v[i]);
                double correction=minimum(.20*dz,maximum(0.,(radius-height)*bedNormal.z));
                x[i]+=bedNormal*correction;
                int ix=ci%nx,iy=ci/nx;
                double sx=(initial[cell(std::min(nx-1,ix+1),iy)]-initial[cell(std::max(0,ix-1),iy)])/(2*h);
                double sy=(initial[cell(ix,std::min(ny-1,iy+1))]-initial[cell(ix,std::max(0,iy-1))])/(2*h);
                V normal=bedNormal;
                double vn=dot(v[i],normal);
                if(vn<0){
                    loadSupport(ci,-vn*m[i]);s.lastHit=clock;
                    V tang=v[i]-normal*vn;double speed=mag(tang);
                    double basalMu=speed<.20?.72:.57;
                    v[i]=tang*maximum(0.,1.-basalMu*(-vn)/maximum(speed,1.e-8));
                }
                add(groundLoss,.5*m[i]*maximum(0.,before-dot(v[i],v[i])));
                if(s.state==2)s.state=1;
            }
            // Enforce inward normal velocity at the same instant as the position
            // constraint. A piece resting on a strap must not integrate free-fall
            // velocity while its geometric drift is repeatedly removed.
            if(mode==1){ski(i,p,old,dt);separate(i,p);}
            if(clock-s.gearHit<dt*.5 && s.state==2)s.state=1;
            V q=local(p,x[i]);
            bool nearGear=std::abs(q.x)<.85 && std::abs(q.y)<.22 && q.z>-.10 && q.z<.34;
            if(height<radius+.009&&mag(v[i])<.60 && clock-s.gearHit>.045) s.quiet+=dt;
            else s.quiet=0;
            if(s.quiet>.025 && !(dustCandidate(s)&&s.abrasionWork>.18*m[i]&&clock-s.lastSliding<.22))requestLanding(i,ci);
            // The fast board departs the local collision corridor. Only actual
            // sustained support with small relative speed can leave with the gear.
            // Released airborne snow continues solving across the full receiving bed.
            if(p.o.y>23.0 && s.state==1 && nearGear && clock-s.gearHit<.045){
                V carrier=(world(p,q)-world(old,q))*(1./dt);
                if(mag(v[i]-carrier)<1.20)s.carrierConfirmed+=dt;
                else s.carrierConfirmed=0;
                if(s.carrierConfirmed>.045){
                    s.state=5;s.carriedLocal=q;add(gearExport,m[i]);
                    add(exportPX,m[i]*v[i].x);add(exportPY,m[i]*v[i].y);add(exportPZ,m[i]*v[i].z);
                }
            }else s.carrierConfirmed=0;
    }
};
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

extern "C" {
void* start(int nx,int ny,double x0,double y0,double h,double dz,int layers,double grid,const double* z,int ns,const double* st,const double* ww,int enabled){
    try{return new Run(nx,ny,x0,y0,h,dz,layers,grid,z,ns,st,ww,enabled);}catch(const std::exception& ex){lastError=ex.what();return nullptr;}
}
void advance(Engine* s,const Pose* poses,int count,double dt){advance_checked(s,poses,count,dt);}
int count(Engine* s){return int(s->x.size());}
void dump(Engine*s,double* surface,double* deposited,double* sink,double* srho,double* topRho,double* pos,double* vel,double* radius,double* mass,double* rho,double* alpha,int* id,int* state,int* links,int* hit,double* stats){

    auto& cache=capture(s);int n=s->particles.n,cells=s->nx*s->ny;
    download(surface,s->surface.ptr,cells);download(deposited,s->depositMass.ptr,cells);
    download(sink,cache.bed.ptr,cells);download(srho,cache.bed.ptr+cells,cells);download(topRho,cache.bed.ptr+2*cells,cells);
    if(n){
        double* f=cache.values.ptr;int* a=cache.labels.ptr;
        download(pos,f,3*n);download(vel,f+Vel*n,3*n);
        download(radius,f+Radius*n,n);download(mass,f+Mass*n,n);download(rho,f+Rho*n,n);download(alpha,f+Alpha*n,n);
        download(id,a,n);download(state,a+State*n,n);download(links,a+Links*n,n);download(hit,a+Hit*n,n);
    }
    double result[]={s->cutMass,s->landedMass,s->externalWork,s->contactKinetic,s->contactImpulse.x,s->contactImpulse.y,s->contactImpulse.z,double(s->nContact),double(s->hitSources),double(s->bonds.size()),double(s->brokenCount),s->fracture,s->poreWork,s->plasticWork,s->peakZ,s->lowerMass,s->lostMass,s->groundLoss,s->reposeTravel,s->supportWork,s->maxSupportSink,double(s->projectedCount),s->maxPositionCorrection,s->projectionTravel,double(s->accessoryRows),s->accessoryWork,s->carriedMass,s->recutMassDistance,s->gearExport,s->exportPX,s->exportPY,s->exportPZ,double(s->roughRows),s->roughWork};
    std::copy(std::begin(result),std::end(result),stats);
}
void scene_data(Engine* s,int n,const double* curve,const double* thick,int count,const V* wake,double windFactor,double slopeGrade){
    s->rockerTable.assign(curve,curve+n);s->thicknessTable.assign(thick,thick+n);
    s->wakeSamples.assign(wake,wake+count);s->windFactor=windFactor;s->grade=slopeGrade;
}
void flights(Engine* s,double* launches,double* contact,double* airRho,double* gear,unsigned char* fine){
    int n=s->particles.n;if(!n)return;auto& c=capture(s);
    download(launches,c.values.ptr+Launch*n,n);download(contact,c.values.ptr+LastHit*n,n);
    download(airRho,c.values.ptr+AirRho*n,n);download(gear,c.values.ptr+GearHit*n,n);download(fine,c.flags.ptr,n);
}
int accessory(Engine* s,int nx,int ny,int nz,double d,const double* o,const unsigned char* mask){
    try{s->accessory.configure(nx,ny,nz,d,{o[0],o[1],o[2]},mask);return 0;}catch(const std::exception& ex){lastError=ex.what();return -1;}
}
int components(Engine* s,int nx,int ny,int nz,double d,const double* o,const unsigned char* mask){
    try{s->attachments.configure(nx,ny,nz,d,{o[0],o[1],o[2]},mask);return 0;}catch(const std::exception& ex){lastError=ex.what();return -1;}
}
int bond_count(Engine* s){return int(s->bonds.size());}
void dump_bonds(Engine* s,int* ids,double* props){
    for(const auto& b:s->bonds){
        *ids++=s->particles[b.a].source;*ids++=s->particles[b.b].source;
        for(double x:{b.L,b.A,b.ft,b.gc,b.k,b.damage,b.plastic})*props++=x;
    }
}
void abrasion(Engine* s,unsigned char* tag,double* work,double* time,double* kinetic){
    int n=s->particles.n;if(!n)return;auto& c=capture(s);
    download(tag,c.flags.ptr+n,n);download(work,c.values.ptr+AbrWork*n,n);download(time,c.values.ptr+AbrTime*n,n);
    download(kinetic,c.values.ptr+AbrEnergy*n,n);
}
void read_schedule(Engine* s,int* ids,int* steps){
    for(size_t i=0;i<s->particles.size();i++){ids[i]=s->particles[i].source;steps[i]=s->birthSteps[i];}
}
void prescribe_schedule(Engine* s,int n,const int* ids,const int* steps){
    s->replayIDs.assign(ids,ids+n);s->replaySteps.assign(steps,steps+n);
}
void finish(Engine* s){delete static_cast<Run*>(s);}
}

extern "C" void sample_wind(int n,double time,double grade,const double* p,double* out){for(int i=0;i<n;i++)air_at(time,p[3*i],p[3*i+1],p[3*i+2],grade,out+3*i);}
