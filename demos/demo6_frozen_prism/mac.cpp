// Marker-and-cell free surface with a monolithic pressure/rigid velocity projection.
// A pressure impulse on each wet rigid face enters the rigid linear and angular equations.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <numeric>
#include <vector>
using V=Eigen::Vector3d;
using Q=Eigen::Quaterniond;
using Grid=std::vector<double>;
struct Marker{Eigen::Vector3f x,u;};
struct FaceGrid{Grid u,m,old;};
struct CoupledFace{int cell;V n,arm;};
#include "wetting.h"
#ifdef PRISM_GPU_PARTICLES
static_assert(sizeof(Marker)==6*sizeof(float),"GPU marker packing");
extern "C" void prism_scatter(int,int,int,double,const float*,int*,double**,double**);
extern "C" void prism_gather(int,int,int,double,double**,double**,double*);
#endif
struct Tank{
 Wetting wetting;
 std::vector<unsigned char> airBand;std::vector<int> flood;
 std::vector<V> skin; std::vector<std::array<int,3>> skinFaces;
 V lineForce=V::Zero(),lineTorque=V::Zero(); double lineLength=0;
 int n,nx,nz,sx,sy,count;double halfX;double h,dt,time=0,mass,waterMass,particleMass;
 V c,v=V::Zero(),omega=V(.4,.7,.2);
 Q q;Eigen::Matrix3d invI,bodyInv;bool chipped=false;
 V com=V::Zero();std::array<V,3> facets;V cuts;double leanX=0,leanY=0;
 std::vector<V> supports;std::vector<std::array<double,8>> blows;double escaped=0;std::string mode;
 std::array<int,3> stride;
 std::array<FaceGrid,3> face;
 std::array<Grid,3> open;Grid diagonal;
 std::vector<Marker> particles;
 std::vector<int> type,active,fluid,diag;
 std::vector<CoupledFace> wet;
 Grid pressure,r,z,d,Ad,rhs,fill,smoothed,jump,crowd,pre;
 std::vector<V> normals;
 std::filesystem::path dir;std::ofstream history;
 int iterations=0;double residual=0,maxspeed=0,initialGridVolume=0,gridVolume=0;
 Tank(int cells,double iceMass,double startZ,std::filesystem::path output,std::string test):n(cells),mass(iceMass),mode(test),dir(output){
    h=.19/n;nz=int(std::ceil(.32/h));double width=std::getenv("PRISM_TANK_INNER_X")?std::stod(std::getenv("PRISM_TANK_INNER_X")):.19;
    nx=std::lround(width/h);halfX=.5*nx*h;sx=nx+4;sy=sx*(n+4);count=sy*(nz+4);stride={1,sx,sy};
    c=V(0,0,startZ);double rad=M_PI/180;
    q=Eigen::AngleAxisd(5*rad,V::UnitZ())*Eigen::AngleAxisd(8*rad,V::UnitY())*Eigen::AngleAxisd(12*rad,V::UnitX());
    invI=Eigen::Matrix3d::Identity()*(6/(mass*.05*.05));
    if(const char* path=std::getenv("PRISM_RIGID_MODEL")){
      std::ifstream model(path); if(!model)throw std::runtime_error("missing rigid integrals");
      Eigen::Matrix3d tensor;for(int k=0;k<3;k++)model>>com[k];
      for(int i=0;i<3;i++)for(int j=0;j<3;j++)model>>tensor(i,j);
      for(int i=0;i<3;i++){for(int j=0;j<3;j++)model>>facets[i][j];model>>cuts[i];}
      model>>leanX>>leanY;if(!model)throw std::runtime_error("incomplete chipped rigid description");
      std::array<double,8> blow;while(model>>blow[0]){for(int k=1;k<8;k++)if(!(model>>blow[k]))throw std::runtime_error("incomplete chisel strike");blows.push_back(blow);}
      std::ifstream hull(std::filesystem::path(path).parent_path()/"collision_support.txt");
      V vertex;while(hull>>vertex[0]>>vertex[1]>>vertex[2])supports.push_back(vertex);
      if(supports.empty())throw std::runtime_error("missing contact support mesh");
      chipped=true;bodyInv=tensor.inverse();invI=q.toRotationMatrix()*bodyInv*q.toRotationMatrix().transpose();
    }
    buildSkin();
    diagonal.resize(count);for(auto& o:open)o.resize(count,1.);
    for(auto& f:face){f.u.resize(count);f.m.resize(count);f.old.resize(count);}
    for(auto a:{&pressure,&r,&z,&d,&Ad,&rhs,&fill,&smoothed,&jump,&crowd,&pre})a->resize(count);
    normals.resize(count,V::Zero());
    for(auto a:{&type,&fluid,&diag})a->resize(count);
    double depth=.12;
    if(mode=="still"){c.z()=50.;omega.setZero();}
    if(mode=="float"){
      depth+=mass/(998*.19*(2*halfX));q=Q::Identity();omega.setZero();
      c.z()=.005+depth+.025-.05*mass/(998*.0001248551);
    }
    const int layers=std::lround(depth/h*2);
    // Equal-mass stratification of the static Young-Laplace water column.
    // Invert the marginal x CDF, then the conditional y CDF, before sampling z.
    const int side=2*n,wide=2*nx;Grid xs(wide*side),ys(wide*side),depths(wide*side),row(wide),marginal(wide+1);
    std::filesystem::path sheet=std::filesystem::path(__FILE__).parent_path()/"data/wetting_glass.txt";
    if(const char* path=std::getenv("PRISM_WALL_TABLE"))sheet=path;
    std::ifstream in(sheet);std::string first;if(!std::getline(in,first))throw std::runtime_error("missing equilibrium wall table: "+sheet.string());
    std::istringstream header(first);double theta,entry;header>>theta;Grid axis;
    while(header>>entry)axis.push_back(entry);
    if(axis.size()<2 || std::abs(theta-wetting.glass)>1e-7)throw std::runtime_error("wall table angle differs from solver");
    std::vector<Grid> heights(axis.size(),Grid(axis.size()));
    for(auto& line:heights){in>>entry;for(auto& item:line)in>>item;}
    if(!in)throw std::runtime_error("incomplete equilibrium wall table");
    auto cap=[&](double x,double y){
      x=std::copysign(std::max(0.,std::abs(x)-(halfX-.095)),x);
      auto coord=[&](double v){return std::clamp<int>(std::upper_bound(axis.begin(),axis.end(),std::abs(v))-axis.begin()-1,0,int(axis.size())-2);};
      int a=coord(x),b=coord(y);double u=(std::abs(x)-axis[a])/(axis[a+1]-axis[a]),w=(std::abs(y)-axis[b])/(axis[b+1]-axis[b]);
      return (1-u)*((1-w)*heights[a][b]+w*heights[a][b+1])+u*((1-w)*heights[a+1][b]+w*heights[a+1][b+1]);
    };
    auto mid=[&](int i){return -.095+(i+.5)*.19/side;};
    for(int i=0;i<wide;i++){
      for(int j=0;j<side;j++)row[i]+=depth+cap(-halfX+(i+.5)*h/2,mid(j));
      marginal[i+1]=marginal[i]+row[i];
    }
    auto inverse=[&](const Grid& cdf,int i,double half){
      const int bins=cdf.size()-1;
      double target=(i+.5)*cdf.back()/bins;int a=std::upper_bound(cdf.begin(),cdf.end(),target)-cdf.begin()-1;
      return -half+2*half*(a+(target-cdf[a])/(cdf[a+1]-cdf[a]))/bins;
    };
    for(int i=0;i<wide;i++){
      double x=inverse(marginal,i,halfX);Grid cdf(side+1);
      for(int j=0;j<side;j++)cdf[j+1]=cdf[j]+depth+cap(x,mid(j));
      for(int j=0;j<side;j++){int a=i*side+j;xs[a]=x;ys[a]=inverse(cdf,j,.095);depths[a]=depth+cap(x,ys[a]);}
    }
    for(int k=0;k<layers;k++)for(int j=0;j<side;j++)for(int i=0;i<wide;i++){
      int a=i*side+j;V x(xs[a],ys[a],.005+(k+.5)*depths[a]/layers);
      if(mode=="float" && sdf(x-c)<0)continue;
      particles.push_back({x.cast<float>(),Eigen::Vector3f::Zero()});
    }
    waterMass=2*halfX*.19*.12*998;particleMass=waterMass/particles.size();
    std::filesystem::create_directories(dir);history.open(dir/"steps.csv");
    std::ofstream(dir/"initial_center.txt")<<c.transpose()<<"\n";
    history<<"time_s,dt_s,cx,cy,cz,vx,vy,vz,wx,wy,wz,qx,qy,qz,qw,wet_faces,pressure_iterations,relative_residual,escaped_kg,max_speed,grid_volume_m3,line_length_m,line_fx_N,line_fy_N,line_fz_N,line_tx_Nm,line_ty_Nm,line_tz_Nm\n";
 }
 int index(int i,int j,int k)const{return i+sx*j+sy*k;}
 V grid(V x)const{return (x-V(-halfX,-.095,.005))/h+V::Constant(2);}
 V center(int a)const{return V(-halfX,-.095,.005)+h*V((a%sx)-1.5,(a/sx%(n+4))-1.5,(a/sy)-1.5);}
 double sdf(V p)const{
    if(chipped){p+=com;p.z()-=leanX*p.x()+leanY*p.y();}
    V d=p.cwiseAbs()-V::Constant(.024);
    double dist=d.cwiseMax(0.).norm()+std::min(d.maxCoeff(),0.)-.001
        -.00016*std::sin(p.dot(V(145,64,92)))*std::cos(p.dot(V(82,-117,69)));
    if(chipped)for(int i=0;i<3;i++)dist=std::max(dist,p.dot(facets[i])-cuts[i]);
    if(!blows.empty() && p.x()>.012 && p.y()<-.014 && p.z()>.014){
      for(const auto& b:blows){
        const bool top=b[0]==0;double x=p.x(),y=top?p.y():-.025,z=top?.025:p.z();
        double dx=1000*p.x()-b[1],dy=1000*(top?p.y():p.z())-b[2];
        double u=(b[3]*dx+b[4]*dy)/b[5],w=(-b[4]*dx+b[3]*dy)/b[6];
        if(std::abs(u)>1.5||std::abs(w)>1.5)continue;
        double floor=.89+.4*u-.15*w-.17*std::abs(w+.31*u-.16)+.065*u*u+.028*std::sin(10*u+1.8*w)*std::exp(-2*(u+.30)*(u+.30));
        double shape=std::min({floor,3.4*(1+u-.14*w),4.6*(1-.52*u*u-w*w-.20*u*w+.13*u),4.2*(1.12-u+.1*w)});
        if(shape>0){double relief=.00016*std::sin(145*x+64*y+92*z)*std::cos(82*x-117*y+69*z);
          dist=std::max(dist,(top?p.z():-p.y())-.025-relief+.001*b[7]*shape);}
      }
    }
    return dist;
 }
 // Radial tessellation of the same star-shaped collision SDF used by the pressure solver.
 void buildSkin(){
    const int side=std::max(10,int(std::ceil(.05/h)));
    for(int axis=0;axis<3;axis++)for(int sign:{-1,1}){
      int offset=skin.size();
      for(int i=0;i<=side;i++)for(int j=0;j<=side;j++){
        V ray=sign*V::Unit(axis);
        ray[(axis+1)%3]=-1.+2.*i/side;ray[(axis+2)%3]=-1.+2.*j/side;
        double lo=0,hi=.05;
        for(int k=0;k<27;k++){double mid=(lo+hi)*.5;if(sdf(mid*ray)<0)lo=mid;else hi=mid;}
        skin.push_back(.5*(lo+hi)*ray);
        if(i&&j){int e=offset+i*(side+1)+j;
          skinFaces.push_back({e-side-2,e-1,e});skinFaces.push_back({e-side-2,e,e-side-1});}
      }
    }
 }
 V iceNormal(const V& world)const{
    V p=q.conjugate()*(world-c),g;
    for(int j=0;j<3;j++){V e=.00015*V::Unit(j);g[j]=sdf(p+e)-sdf(p-e);}
    return q*g.normalized();
 }
 void contactLine(){
    lineLength=0;lineForce.setZero();lineTorque.setZero();
    if(c.z()-.05>.005+nz*h || c.z()+.05<.005)return;
    // A ragged marker density on a submerged solid must not create a contact line.
    // Find air connected to the open top. Only the first two fluid-cell layers
    // surrounding that component can contain the reconstructed diffuse interface.
    airBand.assign(count,0);flood.clear();
    for(int i=2;i<nx+2;i++)for(int j=2;j<n+2;j++){
      int a=index(i,j,nz+1);if(type[a]==0){airBand[a]=1;flood.push_back(a);}
    }
    for(size_t i=0;i<flood.size();i++)for(int s:stride)for(int b:{flood[i]-s,flood[i]+s})
      if(type[b]==0 && !airBand[b]){airBand[b]=1;flood.push_back(b);}
    for(int layer=1;layer<=2;layer++)for(int a:active)if(!airBand[a]){
      for(int s:stride)if(airBand[a-s]==layer || airBand[a+s]==layer){airBand[a]=layer+1;break;}
    }
    std::vector<V> pos(skin.size()),air(skin.size(),V::Zero());Grid level(skin.size(),.5);
    for(size_t i=0;i<skin.size();i++){
      V arm=q*skin[i];pos[i]=c+arm;
      // Sample on the liquid-accessible side of the cut cell, away from its empty solid part.
      V coord=grid(pos[i]+.65*h*iceNormal(pos[i]))-V::Constant(.5);
      if(coord.x()<1||coord.x()>=sx-2||coord.y()<1||coord.y()>=n+2||coord.z()<1||coord.z()>=nz+2)continue;
      double wsum=0,phi=0;air[i].setZero();
      stencil(coord,[&](int a,double w){if(type[a]>=0){wsum+=w;phi+=w*(airBand[a]?fill[a]:1.);air[i]-=w*normals[a];}});
      if(wsum>1.e-8)level[i]=phi/wsum-.5;
    }
    for(const auto& tri:skinFaces){
      std::array<V,2> ends;int hits=0;
      for(int j=0;j<3;j++){
        int a=tri[j],b=tri[(j+1)%3];if((level[a]>0)==(level[b]>0))continue;
        ends[hits++]=pos[a]+(pos[b]-pos[a])*(level[a]/(level[a]-level[b]));
      }
      if(hits!=2)continue;
      V edge=ends[1]-ends[0];double len=edge.norm();if(len<1e-12)continue;
      V at=.5*(ends[0]+ends[1]),ns=(pos[tri[1]]-pos[tri[0]]).cross(pos[tri[2]]-pos[tri[0]]).normalized();
      if(ns.dot(at-c)<0)ns=-ns;
      V tangent=edge/len,up=ns.cross(tangent);
      V outward=air[tri[0]]+air[tri[1]]+air[tri[2]];
      if(up.dot(outward)<0)up=-up;
      V force=Wetting::sigma*len*Wetting::traction(up,ns,wetting.ice);
      lineLength+=len;lineForce+=force;lineTorque+=(at-c).cross(force);
    }
    v+=dt*lineForce/mass;omega+=dt*invI*lineTorque;
 }
 // Face index a holds the velocity crossing from cell a-stride to a.
 template<class F> void stencil(V coord,F apply)const{
    auto base=coord.array().floor().cast<int>().eval();
    V frac=coord-base.matrix().cast<double>();
    for(int k=0;k<2;k++)for(int j=0;j<2;j++)for(int i=0;i<2;i++){
      int a=index(base[0]+i,base[1]+j,base[2]+k);
      double w=(i?frac.x():1-frac.x())*(j?frac.y():1-frac.y())*(k?frac.z():1-frac.z());
      apply(a,w);
    }
 }
 void raster(){
    active.clear();wet.clear();std::fill(type.begin(),type.end(),-1);
    for(int k=2;k<nz+2;k++)for(int j=2;j<n+2;j++)for(int i=2;i<nx+2;i++)type[index(i,j,k)]=0;
    for(auto& f:face){std::fill(f.u.begin(),f.u.end(),0);std::fill(f.m.begin(),f.m.end(),0);}
    std::fill(fluid.begin(),fluid.end(),0);
#ifdef PRISM_GPU_PARTICLES
    double *us[3],*ms[3];for(int t=0;t<3;t++){us[t]=face[t].u.data();ms[t]=face[t].m.data();}
    prism_scatter(particles.size(),sx,count,h,reinterpret_cast<const float*>(particles.data()),fluid.data(),us,ms);
#else
    for(auto& p:particles){
      V coord=grid(p.x.cast<double>());auto ijk=coord.array().floor().cast<int>().eval();
      int a=index(ijk[0],ijk[1],ijk[2]);fluid[a]++;
      for(int t=0;t<3;t++){
        V cf=coord-V::Constant(.5);cf[t]+=.5;auto& f=face[t];
        stencil(cf,[&](int a,double w){f.u[a]+=w*p.u[t];f.m[a]+=w;});
      }
    }
#endif
    Eigen::Matrix3d back=q.toRotationMatrix().transpose();
    for(auto& g:open)std::fill(g.begin(),g.end(),1.);
    for(int k=2;k<nz+2;k++)for(int j=2;j<n+2;j++)for(int i=2;i<nx+2;i++){
      int a=index(i,j,k);V rel=center(a)-c;
      if(rel.squaredNorm()>.055*.055){if(fluid[a]){type[a]=1;active.push_back(a);}continue;}
      for(int t=0;t<3;t++){
        V arm=rel-.5*h*V::Unit(t);double sum=0;
        for(double i:{-.25,.25})for(double j:{-.25,.25}){
          V point=arm+h*(i*V::Unit((t+1)%3)+j*V::Unit((t+2)%3));
          sum+=std::clamp(.5+sdf(back*point)/h,0.,1.);
        }
        open[t][a]=sum*.25;
      }
      const double phi=sdf(back*rel);
      if(phi<-.8*h){type[a]=-2;continue;}
      bool water=fluid[a]>0;
      if(phi<h && !water)for(int s:stride)water=water||fluid[a+s]||fluid[a-s];
      if(water){type[a]=1;active.push_back(a);}
    }
    for(int t=0;t<3;t++){
      auto& f=face[t];
      for(int a=0;a<count;a++)if(f.m[a]>1e-10)f.u[a]/=f.m[a];
      f.old=f.u;
    }
 }
 void capillarity(){
    for(int i=0;i<count;i++)fill[i]=std::min(1.,fluid[i]*particleMass/(998*h*h*h));
    // Exclude solid samples during smoothing. Impose wettability at curvature flux faces below.
    for(int pass=0;pass<3;pass++){
      smoothed=fill;
      for(int a=sy;a<count-sy;a++)if(type[a]>=0){
        double sum=6*fill[a];
        for(int s:stride)for(int j:{a-s,a+s})sum+=type[j]<0?fill[a]:fill[j];
        smoothed[a]=sum/12;
      }
      smoothed.swap(fill);
    }
    for(int a=sy;a<count-sy;a++)if(type[a]>=0){
      V grad;
      for(int t=0;t<3;t++){
        int s=stride[t];grad[t]=(type[a+s]<0?fill[a]:fill[a+s])-(type[a-s]<0?fill[a]:fill[a-s]);
      }
      normals[a]=grad/std::max(1e-8,grad.norm());
    }
    gridVolume=0;
    for(int a=sy;a<count-sy;a++)if(type[a]>=0)
      gridVolume+=std::clamp((fill[a]-.25)/.5,0.,1.)*h*h*h;
    if(initialGridVolume==0)initialGridVolume=gridVolume;
    for(int a:active){
      jump[a]=0;
      bool surface=false;for(int s:stride)surface|=(type[a+s]==0 || type[a-s]==0);
      if(!surface)continue;
      for(int t=0;t<3;t++)for(int sign:{-1,1}){
        int b=a+sign*stride[t],fid=sign<0?a:b;
        bool wall=type[b]==-1,ice=type[b]==-2;
        double aperture=(wall||ice)?0.:open[t][fid];
        double nf=type[b]>=0?.5*(normals[a][t]+normals[b][t]):normals[a][t];
        if(aperture<1-1e-8){
          V ns=wall?V(-sign*V::Unit(t)):iceNormal(center(a)+sign*.5*h*V::Unit(t));
          nf=aperture*nf+(1-aperture)*Wetting::inward(normals[a],ns,wall?wetting.glass:wetting.ice)[t];
        }
        jump[a]-=sign*nf;
      }
      jump[a]*=Wetting::sigma*dt/(998*h*h);
    }
    // Explicit diffusion of resolved liquid momentum, with free-slip fixed walls.
    for(auto& f:face)for(int a=sy;a<count-sy;a++)if(f.m[a]>0){
      double lap=0;
      for(int s:stride)for(int j:{a-s,a+s})if(f.m[j]>0)lap+=f.old[j]-f.old[a];
      f.u[a]+=(.001/998)*dt/(h*h)*lap;
    }
 }
 void tankContact(){
    // Sequential unilateral normal impulses at the rounded box support points.
    for(int pass=0;pass<3;pass++)for(int axis=0;axis<3;axis++)for(int sign:{-1,1}){
      if(axis==2&&sign==1)continue;
      V normal=-sign*V::Unit(axis);
      V direction=normal;
      if(axis==2)direction+=dt*normal.cross(omega);
      V localDir=-(q.conjugate()*direction.normalized());
      V local=.024*localDir.array().sign().matrix()+.001*localDir;
      if(chipped){
        double best=-1.;for(const V& p:supports){double proj=p.dot(localDir);if(proj>best){local=p;best=proj;}}
      }
      V arm=q*local;
      double gap=axis==2?c.z()+arm.z()-.005:(axis==0?halfX:.095)-sign*(c[axis]+arm[axis]);
      if(axis!=2 && (gap>=0 || c.z()+arm.z()>.20))continue;
      V moment=arm.cross(normal);
      double vn=normal.dot(v+omega.cross(arm));
      double limit=axis==2?(.5*arm.norm()*dt*dt*omega.squaredNorm()-gap)/dt:-.15*gap/dt;
      double impulse=std::max(0.,(limit-vn)/(1/mass+moment.dot(invI*moment)));
      v+=impulse/mass*normal;omega+=impulse*invI*moment;
    }
 }
 void apply(const Grid& x,Grid& out){
    V body=V::Zero(),torque=V::Zero();
    for(auto& f:wet){body+=f.n*x[f.cell];torque+=f.arm*x[f.cell];}
    body*=998*h*h*h/mass;torque=998*h*h*h*invI*torque;
    for(int a:active){
      double y=diagonal[a]*x[a];
      for(int t=0;t<3;t++){int s=stride[t];
        if(type[a+s]==1)y-=open[t][a+s]*x[a+s];if(type[a-s]==1)y-=open[t][a]*x[a-s];
      }
      out[a]=y;
    }
    for(auto& f:wet)out[f.cell]+=f.n.dot(body)+f.arm.dot(torque);
 }
 double dot(const Grid&a,const Grid&b){double sum=0;for(int i:active)sum+=a[i]*b[i];return sum;}
 void precondition(){
    // IC(0) on the MAC Laplacian; rigid Schur terms stay in the exact operator.
    for(int a:active){
      double y=r[a];for(int t=0;t<3;t++){int j=a-stride[t];if(type[j]==1)y+=open[t][a]*pre[j]*z[j];}
      z[a]=y*pre[a];
    }
    for(auto iter=active.rbegin();iter!=active.rend();iter++){
      int a=*iter;double sum=0;for(int t=0;t<3;t++){int j=a+stride[t];if(type[j]==1)sum+=open[t][j]*z[j];}
      z[a]=pre[a]*(z[a]+pre[a]*sum);
    }
 }
 double surfaceDistance(int liquid,int air)const{
    double a=fill[liquid]-.5,b=fill[air]-.5;
    return std::clamp(a/std::max(1e-8,a-b),.10,1.);
 }
 void project(){
    if(mode!="still")v.z()-=9.81*dt;
    for(int a:active){
      double div=0;diagonal[a]=0;
      V force=V::Zero(),moment=V::Zero();
      for(int t=0;t<3;t++)for(int sign:{-1,1}){
        int b=a+sign*stride[t],f=a+(sign>0?stride[t]:0);
        if(type[b]==-1)continue;
        const double w=type[b]==-2?0.:open[t][f];
        double theta=type[b]==0?surfaceDistance(a,b):1.;
        diagonal[a]+=w/theta;
        if(type[b]==0)div-=w*jump[a]/theta;
        div+=sign*w*(face[t].u[f]-(t==2?9.81*dt:0));
        if(w<1){
          V normal=(1-w)*sign*V::Unit(t);
          V arm=center(a)+sign*.5*h*V::Unit(t)-c;
          force+=normal;moment+=arm.cross(normal);
        }
      }
      if(force.squaredNorm()+moment.squaredNorm()>1e-16){
        wet.push_back({a,force,moment});div+=force.dot(v)+moment.dot(omega);
      }
      double total=4*fluid[a],weight=4;
      for(int ds:stride)for(int j:{a-ds,a+ds})if(type[j]>=0){total+=fluid[j];weight++;}
      crowd[a]=total*particleMass/(weight*998*h*h*h);
      bool interior=true;
      for(int ds:stride)for(int j:{a-ds,a+ds})if(type[j]==0)interior=false;
      double target=initialGridVolume*(1-escaped/waterMass);
      double dilation=(target-gridVolume)/(.20*target);
      rhs[a]=-div+h*dilation+(interior?h*.35*std::clamp(crowd[a]-1.,-.4,.4):0.);
      double pivot=diagonal[a];
      for(int t=0;t<3;t++){int j=a-stride[t];if(type[j]==1)pivot-=std::pow(open[t][a]*pre[j],2);}
      pre[a]=1/std::sqrt(std::max(.30*diagonal[a],std::max(.2,pivot)));
    }
    // A flooded subcell gap at a tank wall has no MAC pressure centre. Extend
    // pressure laterally from its nearest resolved entrance. The same row receives
    // the normal volume flux and its transpose returns the impulse to the body.
    for(int a=sy;a<count-sy;a++)if(type[a]==-2){
      for(int t=0;t<3;t++)for(int sign:{-1,1}){
        if(type[a+sign*stride[t]]!=-1)continue;
        int donor=-1;int best=100000;
        for(int i=-int(.06/h);i<=int(.06/h);i++)
          for(int j=-int(.06/h);j<=int(.06/h);j++){
            const int b=a+i*stride[(t+1)%3]+j*stride[(t+2)%3];
            if(b<0||b>=count||type[b]!=1||i*i+j*j>=best)continue;
            V separation=center(b)-center(a);
            if(std::abs(separation[t])>1.e-6||separation.squaredNorm()>.06*.06)continue;
            donor=b;best=i*i+j*j;
          }
        if(donor<0)continue;
        V normal=-sign*V::Unit(t);
        V arm=center(a)+sign*.5*h*V::Unit(t)-c;
        V moment=arm.cross(normal);
        wet.push_back({donor,normal,moment});
        rhs[donor]-=normal.dot(v)+moment.dot(omega);
      }
    }
    // Pressure impulse / (rho*dx). Warm-start accelerated preconditioned CG.
    apply(pressure,Ad);
    for(int a:active)r[a]=rhs[a]-Ad[a];
    precondition();for(int a:active)d[a]=z[a];
    double rz=dot(r,z),tol=std::max(1e-22,dot(rhs,rhs)*1e-10);
    for(iterations=0;iterations<240 && dot(r,r)>tol;iterations++){
      apply(d,Ad);double denom=dot(d,Ad);if(denom<1e-25)break;
      double alpha=rz/denom;
      for(int a:active){pressure[a]+=alpha*d[a];r[a]-=alpha*Ad[a];}
      precondition();
      double next=dot(r,z),beta=next/std::max(1e-30,rz);rz=next;
      for(int a:active)d[a]=z[a]+beta*d[a];
    }
    residual=std::sqrt(dot(r,r)/std::max(1e-25,dot(rhs,rhs)));
    for(auto& f:wet){
      const double J=998*h*h*h*pressure[f.cell];
      v+=J/mass*f.n;omega+=J*invI*f.arm;
    }
    for(int t=0;t<3;t++){
      auto& f=face[t];int s=stride[t];
      for(int a=s;a<count;a++){
        int l=type[a-s],rr=type[a];
        if(l==1||rr==1){
          if(l==-1||rr==-1)f.u[a]=0;
          else if(l==-2||rr==-2||open[t][a]<1e-3)f.u[a]=(v+omega.cross(center(a)-.5*h*V::Unit(t)-c))[t];
          else {
            double theta=l==0?surfaceDistance(a,a-s):(rr==0?surfaceDistance(a-s,a):1.);
            f.u[a]+=((l==1?pressure[a-s]:jump[a])-(rr==1?pressure[a]:jump[a-s]))/theta-(t==2?9.81*dt:0);
          }
          f.m[a]=1;
        }else f.m[a]=0;
      }
      // Extend only into the one-cell sampling band used by liquid markers.
      for(int a=sy;a<count-sy;a++)if(f.m[a]==0){
        double sum=0;int neighbors=0;
        for(int ds:stride)for(int j:{a-ds,a+ds})if(f.m[j]==1){sum+=f.u[j];neighbors++;}
        if(neighbors){f.u[a]=sum/neighbors;f.m[a]=2;}
      }
    }
 }
 void step(double stop){
    dt=std::min({.003,.42*h/std::max(.15,maxspeed+std::sqrt(9.81*h)),.4*std::sqrt(998*h*h*h/Wetting::sigma),stop-time});
    dt=(stop-time)/std::ceil((stop-time)/dt);
    if(chipped){auto R=q.toRotationMatrix();invI=R*bodyInv*R.transpose();
      omega+=dt*invI*(invI.inverse()*omega).cross(omega);}
    raster();capillarity();contactLine();project();tankContact();c+=dt*v;
    if(omega.norm()>1e-12)q=(Q(Eigen::AngleAxisd(omega.norm()*dt,omega.normalized()))*q).normalized();
    auto R=q.toRotationMatrix();maxspeed=v.norm()+.044*omega.norm();
    size_t keep=0;
#ifdef PRISM_GPU_PARTICLES
    static Grid sample;sample.resize(6*particles.size());double *us[3],*old[3];
    for(int t=0;t<3;t++){us[t]=face[t].u.data();old[t]=face[t].old.data();}
    prism_gather(particles.size(),sx,count,h,us,old,sample.data());
#endif
    for(auto& p:particles){
      V x=p.x.cast<double>(),coord=grid(x),u,delta;
#ifdef PRISM_GPU_PARTICLES
      size_t id=&p-particles.data();u=Eigen::Map<V>(&sample[id*6]);delta=Eigen::Map<V>(&sample[id*6+3]);
#else
      for(int t=0;t<3;t++){
        V cf=coord-V::Constant(.5);cf[t]+=.5;double vel=0,dv=0;
        auto& f=face[t];stencil(cf,[&](int a,double w){vel+=w*f.u[a];dv+=w*(f.u[a]-f.old[a]);});u[t]=vel;delta[t]=dv;
      }
#endif
      V up=.97*(p.u.cast<double>()+delta)+.03*u;
      x+=dt*u;
      V local=R.transpose()*(x-c);
      if(local.squaredNorm()<.002 && sdf(local)<0){
        V d=local.cwiseAbs()-V::Constant(.024),normal=d.cwiseMax(0.);
        if(normal.norm()<1e-12){Eigen::Index j;d.maxCoeff(&j);normal=V::Unit(j);}
        normal=R*(normal.normalized().array()*local.array().sign()).matrix();
        if(chipped){V grad;for(int k=0;k<3;k++)grad[k]=sdf(local+1e-6*V::Unit(k))-sdf(local-1e-6*V::Unit(k));
          if(grad.squaredNorm()>1e-24)normal=R*grad.normalized();}
        x-=sdf(local)*normal;
        V wall=v+omega.cross(x-c);up-=std::min(0.,(up-wall).dot(normal))*normal;
      }
      if(!x.allFinite()||!up.allFinite())throw std::runtime_error("non-finite liquid marker before CUDA transfer");
      bool outside=std::abs(x[0])>=halfX||std::abs(x[1])>=.095;
      if((outside&&x.z()>.20)||x.z()>.005+(nz-.5)*h){escaped+=particleMass;continue;}
      for(int t=0;t<2;t++)if(std::abs(x[t])>=(t==0?halfX:.095)){up[t]=0;x[t]=std::copysign((t==0?halfX:.095)-1e-7,x[t]);}
      if(x.z()<.005){x.z()=.0050001;up.z()=std::max(0.,up.z());}
      maxspeed=std::max(maxspeed,up.norm());particles[keep++]={x.cast<float>(),up.cast<float>()};
    }
    particles.resize(keep);time+=dt;
    if(!std::isfinite(maxspeed)||maxspeed>12||!c.allFinite())throw std::runtime_error("unstable step");
    history<<time<<','<<dt;
    for(auto a:{c,v,omega})for(int j=0;j<3;j++)history<<','<<a[j];
    history<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<','<<wet.size()<<','<<iterations<<','<<residual<<','<<escaped<<','<<maxspeed<<','<<gridVolume<<','<<lineLength;
    for(const V& a:{lineForce,lineTorque})for(int j=0;j<3;j++)history<<','<<a[j];
    history<<'\n';
 }
 void save(int i){
    std::ofstream f(dir/("particles_"+std::to_string(i)+".bin"),std::ios::binary);
    for(auto& p:particles){f.write((char*)p.x.data(),12);f.write((char*)p.u.data(),12);}
    history.flush();
    std::cout<<"snapshot "<<i<<"/180 physical_s="<<time<<" steps_residual="<<residual<<std::endl;
 }
};
int main(int argc,char**argv){
 if(argc!=6&&argc!=7)return 2;
 Tank sim(std::stoi(argv[1]),std::stod(argv[2]),std::stod(argv[3]),argv[5],argc==7?argv[6]:"drop");
 double end=std::stod(argv[4]);sim.save(0);
 for(int i=1;i<=180;i++){
   double target=i<=90?i*.8/90:.8+(i-90)*4.2/90;
   if(target>end+1e-12)break;
   while(sim.time<target-1e-10)sim.step(target);
   if(!std::getenv("PRISM_SAMPLE_ENDPOINT_ONLY") || i==180 || (i<90?(i+1)*.8/90:.8+(i+1-90)*4.2/90)>end+1e-12)sim.save(i);
   else{sim.history.flush();std::cout<<"integrated "<<i<<" physical_s="<<sim.time<<std::endl;}
 }
}
