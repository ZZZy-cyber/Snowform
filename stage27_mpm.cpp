// One grid, one mass per particle, up to two velocity fields around a single finite crack.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <limits>
#include "stage27_material.hpp"
namespace {
struct V {
    double x=0,y=0;
    V operator+(V b)const{return {x+b.x,y+b.y};}
    V operator-(V b)const{return {x-b.x,y-b.y};}
    V operator*(double a)const{return {x*a,y*a};}
    V& operator+=(V b){x+=b.x;y+=b.y;return *this;}
};
V rd(const double* p){return {p[0],p[1]};}
double dot(V a,V b){return a.x*b.x+a.y*b.y;}
double cross(V a,V b){return a.x*b.y-a.y*b.x;}
V perp(V a){return {-a.y,a.x};}
double mag(V a){return std::sqrt(dot(a,a));}
V mv(const double *a,V v){return {a[0]*v.x+a[1]*v.y,a[2]*v.x+a[3]*v.y};}
struct Weight {int id; double w; V grad,r;};
struct Node {double m=0;V mom,force,external,u,ref;double gm=0; V gv,u0,Jcoh,Jnormal,Jfriction,Jground,Jgrip;};
struct Constraint {std::vector<std::pair<int,double>> terms; V n,t; double g=0,j=0,jt=0,mu=0,inv=0,vin=0;int kind=0,station=-1;};
void term(Constraint&c,int k,double v){
    for(auto &pair:c.terms)if(pair.first==k){pair.second+=v;return;}
    c.terms.emplace_back(k,v);
}
V rel(const Constraint& c,const std::vector<Node>& g){V u;for(auto k:c.terms)u+=g[k.first].u*k.second;return u;}
void impulse(const Constraint& c,std::vector<Node>& g,V j){
    for(auto k:c.terms){auto &nd=g[k.first];if(nd.m>0)nd.u+=j*(k.second/nd.m);}
}
void moments(double f,double* w,double* dw){
    w[0]=.5*(1.5-f)*(1.5-f);w[1]=.75-(f-1)*(f-1);w[2]=.5*(f-.5)*(f-.5);
    dw[0]=f-1.5;dw[1]=2*(1-f);dw[2]=f-.5;
}
bool crosses(V x,V y,V a,V b){
    V u=y-x,s=b-a;double den=cross(u,s);
    if(std::abs(den)<1e-18)return false;
    double l=cross(a-x,s)/den,t=cross(a-x,u)/den;
    return l>0 && l<=1 && t>=0 && t<1;
}
#include "stage27_surface_contact.hpp"
}
// Kinematics are in world x,z and the reference crack is in the original body.
// Each station carries four particles per lip. Reconstructed lip motion is evaluated
// with the same interpolation Jacobian used to distribute its traction and impulses.
extern "C" int step27(
    int n,const double* X,double*x,double*v,double*C,double*F,double*H,const double*prop,
    double* tau,double* en,double dx,double dt,double angle,const double* phase,
    int ns,const double* seg,int through,int tip_guard,const int* side,const int* support,const double* sw,
    const double* station,const double* trace_offsets,double* maxgap,double* obs,double* post_velocity,double friction,
    const double* force,const double* grip,const double* bed,int nit,double* log,int* fields,
    int nlip,const double* lipref,const int* lipsupport,const double* lipweights,const double* lipoffset,const int* bins) {
    if(n<1 || n>200000)return 1;
    double co=std::cos(angle),si=std::sin(angle);
    V e{co,si},f{-si,co},shift=e*(phase[0]*dx)+f*(phase[1]*dx);
    int xmin=1000000000,xmax=-xmin,ymin=xmin,ymax=-xmin;
    std::vector<std::array<int,2>> base(n);
    for(int p=0;p<n;p++){
        V pt=rd(x+2*p)-shift;int i=std::floor(dot(pt,e)/dx-.5),j=std::floor(dot(pt,f)/dx-.5);
        base[p]={i,j};xmin=std::min(xmin,i);xmax=std::max(xmax,i+2);ymin=std::min(ymin,j);ymax=std::max(ymax,j+2);
    }
    int ny=ymax-ymin+1;size_t size=size_t(xmax-xmin+1)*ny;
    if(size>5000000)return 2;
    std::vector<Node> g(2*size);std::vector<V> refsum(size);std::vector<double> msum(size,0);
    std::vector<std::array<Weight,9>> shape(n);
    std::fill(log,log+24,0.);
    for(int p=0;p<n;p++){
        V xp=rd(x+2*p),X0=rd(X+2*p),u=xp-shift;
        double wx[3],wy[3],ax[3],ay[3];int i=base[p][0],j=base[p][1];double* A=F+4*p;
        const auto P=prop+8*p;double mass=P[0]*P[7],J=A[0]*A[3]-A[1]*A[2];
        moments(dot(u,e)/dx-i,wx,ax);moments(dot(u,f)/dx-j,wy,ay);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            int k=(i+a-xmin)*ny+j+b-ymin;double w=wx[a]*wy[b];
            V r=e*((i+a)*dx)+f*((j+b)*dx)+shift-xp;
            V grad=(e*(ax[a]*wy[b])+f*(wx[a]*ay[b]))*(1./dx);
            shape[p][3*a+b]={k,w,grad,r};
            if(ns && !through){
                double mw=mass*w; V R{(A[3]*r.x-A[1]*r.y)/J,(-A[2]*r.x+A[0]*r.y)/J};
                refsum[k]+=(X0+R)*mw;msum[k]+=mw;
            }
        }
    }
    std::vector<char> ahead(size,0);
    if(ns && !through){
        std::vector<std::array<bool,2>> tip(ns,{true,true});
        for(int h=0;h<ns;h++)for(int i=0;i<2;i++)for(int j=0;j<ns;j++)if(h!=j){
            V end=rd(seg+4*h+2*i);
            if(mag(end-rd(seg+4*j))<1e-11 || mag(end-rd(seg+4*j+2))<1e-11)tip[h][i]=false;
        }
        for(size_t k=0;k<size;k++)if(msum[k]>0){
            V node=refsum[k]=refsum[k]*(1/msum[k]);double best=std::numeric_limits<double>::infinity();
            for(int h=0;h<ns;h++){
                V a=rd(seg+4*h),d=rd(seg+4*h+2)-a;double u=dot(node-a,d)/dot(d,d);
                V r=node-(a+d*std::clamp(u,0.,1.));double r2=dot(r,r);
                if(r2<best){best=r2;ahead[k]=(u<0 && tip[h][0]) || (u>1 && tip[h][1]);}
            }
        }
    }
    for(int p=0;p<n;p++){
        V X0=rd(X+2*p),vp=rd(v+2*p);const double* P=prop+8*p;double mass=P[0]*P[7];
        const double *T=tau+3*p;
        for(auto &s:shape[p]){
            int bit=through?side[p]:0;
            if(ns&&!through&&(!tip_guard||!ahead[s.id]))for(int h=0;h<ns;h++)bit^=crosses(X0,refsum[s.id],rd(seg+4*h),rd(seg+4*h+2));
            s.id=2*s.id+bit;Node& nd=g[s.id];double mw=mass*s.w;
            V ap=vp+mv(C+4*p,s.r);
            nd.m+=mw;nd.mom+=ap*mw;
            nd.force+=V{T[0]*s.grad.x+T[1]*s.grad.y,T[1]*s.grad.x+T[2]*s.grad.y}*(-P[7]);
            nd.external+=rd(force+2*p)*s.w;
            if(std::isfinite(grip[2*p])){nd.gm+=mw;nd.gv+=rd(grip+2*p)*mw;}
        }
    }
    for(size_t k=0;k<g.size();k++){
        auto &z=g[k];if(z.m<=1e-30)continue;
        z.u=z.mom*(1/z.m);z.u0=z.u;
        log[0]+=z.m;log[1]+=.5*z.m*dot(z.u,z.u);
        if((k&1) && g[k-1].m>1e-18 && z.m>1e-18){log[2]++;if(ahead[k/2])log[17]++;}
        z.u+=z.force*(dt/z.m);
        V j=z.external*dt;log[3]+=j.x;log[4]+=j.y;log[5]+=dot(z.u+j*(.5/z.m),j);z.u+=j*(1/z.m);
    }
    std::vector<Constraint> contacts;contacts.reserve(2*ns+n/4);
    std::vector<Constraint> gauss;
    bool separated=through && nlip>=2;
    for(int h=0;separated && h<2*ns;h++)if(maxgap[h]<2*station[6*h+5]/station[6*h+4])separated=false;
    for(int h=0;h<2*ns;h++){
        auto st=station+6*h;V ref=rd(st),tangent=rd(st+2);double ft=st[4],Gc=st[5];
        V xx[2],dir[2];Constraint c;c.station=h;c.kind=1;c.mu=friction;
        for(int lip=0;lip<2;lip++)for(int b=0;b<4;b++){
            int off=h*8+lip*4+b,p=support[off];double w=sw[off];
            V dr=mv(F+4*p,ref+rd(trace_offsets+4*h+2*lip)-rd(X+2*p));
            xx[lip]+=(rd(x+2*p)+dr)*w;dir[lip]+=mv(F+4*p,tangent)*w;
            for(auto s:shape[p])if(s.w>1e-15)term(c,s.id,(lip?1:-1)*w*(s.w+dot(s.grad,dr)));
        }
        V mid=(xx[1]+xx[0])*.5;
        V tt=dir[0]+dir[1];c.t=tt*(1./std::max(mag(tt),1e-16));c.n=perp(c.t);
        V jump=xx[1]-xx[0];c.g=dot(jump,c.n);auto o=obs+9*h;
        o[0]=c.g;o[1]=mid.x;o[2]=mid.y;o[3]=c.n.x;o[4]=c.n.y;o[5]=dot(rel(c,g),c.n);o[6]=0;o[7]=0;
        // Extrinsic linear tension-softening cohesion, secant unloading, zero compression.
        double dc=2*Gc/ft,peak=maxgap[h]=std::max(maxgap[h],std::max(c.g,0.)),T=0;
        if(peak<dc && c.g>=-1e-14)T=ft*(1-peak/dc)*(peak<=1e-14?1:std::max(c.g,0.)/peak);
        double area=mag(rd(seg+4*(h/2)+2)-rd(seg+4*(h/2)))*.5;
        // station weights are reference lengths; P[7] already contains width. width passed in log? station is supplied with ft,Gc both per unit width scaled by the specimen width.
        const V Jcoh=c.n*(-dt*T*area);
        impulse(c,g,Jcoh);for(auto term:c.terms)g[term.first].Jcoh+=Jcoh*term.second;
        o[8]=peak>=dc?1.:peak/dc;
        log[6]+=.5*T*std::max(c.g,0.)*area;log[7]+=.5*ft*std::min(peak,dc)*area;
        if(!separated){log[8]=std::max(log[8],std::max(0.,-c.g));contacts.push_back(std::move(c));}
        else gauss.push_back(std::move(c));
    }
    if(separated)surface_contacts(n,X,x,F,shape,g,nlip,lipref,lipsupport,lipweights,lipoffset,bins,dx,dt,friction,contacts,log);
    for(int p=0;p<n;p++)if(std::isfinite(bed[4*p+2]) && bed[4*p+2]<1.6*dx){
        Constraint c;c.kind=2;c.n=rd(bed+4*p);c.t=perp(c.n);c.g=bed[4*p+2];c.mu=bed[4*p+3];
        for(auto s:shape[p])if(s.w>1e-15)term(c,s.id,s.w);
        contacts.push_back(std::move(c));
    }
    for(auto &z:g)if(z.gm>0 && z.gm>.5*z.m){
        auto target=z.gv*(1/z.gm);V j=(target-z.u)*z.m;
        log[3]+=j.x;log[4]+=j.y;log[5]+=dot(target+z.u,j)*.5;
        log[14]+=dot(target,j);log[15]+=dot(target+z.u,j)*.5;z.u=target;z.Jgrip=j;
    }
    for(auto&c:contacts){
        c.vin=dot(rel(c,g),c.n);
        for(auto pair:c.terms)if(g[pair.first].m>1e-30)c.inv+=pair.second*pair.second/g[pair.first].m;
    }
    for(int it=0;it<nit;it++)for(auto&c:contacts){
        if(c.inv<1e-18)continue;
        V u=rel(c,g); double vn=dot(u,c.n),vt=dot(u,c.t);
        double target=-std::max(c.g,0.)/dt;
        double j=std::max(0.,c.j+(target-vn)/c.inv);
        // Friction activates with a compressive contact impulse only.
        double jt=std::clamp(c.jt-vt/c.inv,-c.mu*j,c.mu*j);
        V impulse0=c.n*(j-c.j)+c.t*(jt-c.jt);
        double W=dot(impulse0,u)+.5*dot(impulse0,impulse0)*c.inv;
        impulse(c,g,impulse0);
        if(c.kind==1)log[9]-=W;
        else{log[10]-=W;log[3]+=impulse0.x;log[4]+=impulse0.y;}
        c.j=j;c.jt=jt;
    }
    for(auto&c:contacts)if(c.kind==1){
        log[11]+=c.j;log[12]+=std::abs(c.jt);
        auto o=obs+9*c.station;o[6]+=c.j;o[7]+=c.jt;
        V w=rel(c,g);
        if(!separated){post_velocity[2*c.station]=w.x;post_velocity[2*c.station+1]=w.y;}
        log[20]+=c.j*dot(w,c.n);log[21]+=c.j*c.vin;
    }
    for(auto&c:gauss){V w=rel(c,g);post_velocity[2*c.station]=w.x;post_velocity[2*c.station+1]=w.y;}
    for(const auto& c:contacts)for(auto term:c.terms){
        auto& z=g[term.first];
        if(c.kind==1){z.Jnormal+=c.n*(c.j*term.second);z.Jfriction+=c.t*(c.jt*term.second);}
        else z.Jground+=(c.n*c.j+c.t*c.jt)*term.second;
    }
    for(auto&z:g){
        log[13]+=.5*z.m*dot(z.u,z.u);
        const V mean=(z.u+z.u0)*.5;
        log[22]+=dot(z.force*dt,mean);log[23]+=dot(z.external*dt,mean);
        log[24]+=dot(z.Jcoh,mean);log[25]+=dot(z.Jnormal,mean);
        log[26]+=dot(z.Jfriction,mean);log[27]+=dot(z.Jground,mean);log[28]+=dot(z.Jgrip,mean);
    }
    for(int p=0;p<n;p++){
        V u;double L[4]={},A[4]={};auto z=C+4*p,t=F+4*p;int mask=0;
        for(auto s:shape[p]){
            V q=g[s.id].u;u+=q*s.w;
            L[0]+=q.x*s.grad.x;L[1]+=q.x*s.grad.y;L[2]+=q.y*s.grad.x;L[3]+=q.y*s.grad.y;
            double d=4*s.w/(dx*dx);
            A[0]+=q.x*s.r.x*d;A[1]+=q.x*s.r.y*d;A[2]+=q.y*s.r.x*d;A[3]+=q.y*s.r.y*d;
            if(g[s.id^1].m>1e-18 && s.w>1e-12)mask|=1<<(s.id&1);
        }
        log[16]+=dt*dot(rd(force+2*p),u);
        fields[p]=mask;x[2*p]+=dt*u.x;x[2*p+1]+=dt*u.y;v[2*p]=u.x;v[2*p+1]=u.y;
        // Exponential map for the local velocity gradient (2x2 Cayley-Hamilton).
        double a=.5*(L[0]+L[3])*dt,b=(L[0]-L[3])*.5*dt,k=b*b+L[1]*L[2]*dt*dt;
        double h=std::sqrt(std::abs(k)), cs=k>=0?std::cosh(h):std::cos(h);
        double sinc=h<1e-7?1+k/6.:(k>=0?std::sinh(h)/h:std::sin(h)/h);
        double ex=std::exp(a);double d00=ex*(cs+b*sinc),d11=ex*(cs-b*sinc),d01=ex*sinc*L[1]*dt,d10=ex*sinc*L[2]*dt;
        double old[4];std::copy(t,t+4,old);
        t[0]=d00*old[0]+d01*old[2];t[1]=d00*old[1]+d01*old[3];t[2]=d10*old[0]+d11*old[2];t[3]=d10*old[1]+d11*old[3];
        std::copy(A,A+4,z);const double *P=prop+8*p;
        snow27::Response r;
        if(!snow27::material(t,P[0],P[1],P[2],P[3],P[4],P[5],P[6],H+7*p,r,true))return p+10;
        std::copy(r.tau,r.tau+3,tau+3*p);en[p]=r.energy;
    }
    return 0;
}
