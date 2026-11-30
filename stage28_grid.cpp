// Full three-dimensional quadratic APIC grid with arbitrary local velocity fields.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
struct V {
    double x=0,y=0,z=0;
    double& operator[](int k){return k==0?x:k==1?y:z;}
    double operator[](int k)const{return k==0?x:k==1?y:z;}
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double q)const{return {q*x,q*y,q*z};}
    V& operator+=(V b){x+=b.x;y+=b.y;z+=b.z;return *this;}
};
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double norm(V a){return std::sqrt(dot(a,a));}
V rd(const double *a){return {a[0],a[1],a[2]};}
void wr(double *a,V v){a[0]=v.x;a[1]=v.y;a[2]=v.z;}
V mv(const double*a,V v){return {dot(rd(a),v),dot(rd(a+3),v),dot(rd(a+6),v)};}
V col(const double*a,int j){return {a[j],a[j+3],a[j+6]};}
double det(const double*a){return dot(rd(a),cross(rd(a+3),rd(a+6)));}
double frob(const double*a){double v=0;for(int i=0;i<9;i++)v+=a[i]*a[i];return v;}
void moments(double f,double*w,double*d){w[0]=.5*(1.5-f)*(1.5-f);w[1]=.75-(f-1)*(f-1);w[2]=.5*(f-.5)*(f-.5);d[0]=f-1.5;d[1]=2*(1-f);d[2]=f-.5;}
bool advanceF(double* F,const double*L,double dt){
    // Cayley increment is orthogonal for skew L and accurate to second order for a fixed rate.
    double A[9],B[9]; for(int j=0;j<9;j++){double id=j%4==0;A[j]=id-.5*dt*L[j];B[j]=id+.5*dt*L[j];}
    double J=det(A);if(!(J>1.e-8))return false;
    V r0=cross(rd(A+3),rd(A+6))*(1/J),r1=cross(rd(A+6),rd(A))*(1/J),r2=cross(rd(A),rd(A+3))*(1/J);
    double out[9];for(int j=0;j<3;j++){
        V a=mv(B,col(F,j));V b=r0*a.x+r1*a.y+r2*a.z;
        for(int k=0;k<3;k++)out[3*k+j]=b[k];
    }
    std::copy(out,out+9,F);return det(F)>0;
}
struct Weight{int id,field;double w;V R,grad;};
struct Node{int id=0,label=0;V pos,u,u0,imposed,fp,fb,Jn,Jf,Jb,Js,Jg;double m=0,grip_m=0;};
struct Constraint{
    int punch_particle=-1,sole_particle=-1; V sole_point;
    std::array<int,54> id;std::array<double,54> coeff;int count=0,mode=0;bool parcel_pair=false;V n,jt,carrier;double gap=0,mu=0,jn=0,inv=0;
    void add(int k,double a){for(int i=0;i<count;i++)if(id[i]==k){coeff[i]+=a;return;}id[count]=k;coeff[count++]=a;}
};
// A borrowed, immutable, tightly packed x/y/z field. Pose maps boot-local to world.
struct Sole {
    const float *field=nullptr; int dims[3]={}; double pitch=0,mu=0;
    V lower,center,velocity,omega; double R[9]={};
    V linear_world(V q) const {return mv(R,q);}
    V local(V p) const {V d=p-center;return {dot(col(R,0),d),dot(col(R,1),d),dot(col(R,2),d)};}
    bool sample(V q,double &distance,V &normal) const {
        int i[3];double f[3];
        for(int a=0;a<3;a++){double u=(q[a]-lower[a])/pitch;
            if(!(u>=0 && u<dims[a]-1))return false;
            i[a]=int(u);f[a]=u-i[a];}
        distance=0;V grad;
        for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
            double wx=a?f[0]:1-f[0],wy=b?f[1]:1-f[1],wz=c?f[2]:1-f[2];
            double v=field[((i[0]+a)*dims[1]+i[1]+b)*dims[2]+i[2]+c];
            distance+=v*wx*wy*wz;
            grad+=V{(a?1.:-1.)*wy*wz,wx*(b?1.:-1.)*wz,wx*wy*(c?1.:-1.)}*v;
        }
        double length=norm(grad);if(length<1e-12)return false;
        normal=linear_world(grad*(1./length));return true;
    }
};
struct Grid { Sole sole; std::vector<double> sole_map;
    bool punch_active=false; V punch_bottom,punch_velocity; double punch_radius=0,punch_height=0,punch_mu=0;
    std::vector<double> punch_impulses;
    int n=0,lo[3],dim[3];double h=0;std::vector<std::array<Weight,27>> shape;
    std::vector<Node> nodes;std::vector<int> primary;
};
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void trace(Constraint&c,const std::array<Weight,27>& ss,V off,double sign){
    for(auto&q:ss)if(q.w>1.e-25)c.add(q.field,sign*(q.w+dot(q.grad,off)));
}
V rel(const Constraint& c,const std::vector<Node>&g){V r=c.carrier;for(int j=0;j<c.count;j++)r+=g[c.id[j]].u*c.coeff[j];return r;}
void apply(const Constraint &c,std::vector<Node>&g,V jn,V jt){
    for(int j=0;j<c.count;j++){
        auto&v=g[c.id[j]];double a=c.coeff[j];V p=(jn+jt)*a;v.u+=p*(1/v.m);
        if(c.mode==0){v.Jn+=jn*a;v.Jf+=jt*a;}else if(c.mode==1)v.Jb+=p;else v.Js+=p;
    }
}
}
extern "C" Grid* sf28_create(){return new Grid;}
// A guided, displacement-controlled cylinder. Its actuator supplies the
// reaction impulse; the finite tool mass enters the external actuator ledger.
extern "C" void sf28_set_punch(Grid* g,const double* bottom,const double* velocity,double radius,double height,double mu){
    g->punch_active=bottom!=nullptr;
    if(bottom){g->punch_bottom=rd(bottom);g->punch_velocity=rd(velocity);g->punch_radius=radius;g->punch_height=height;g->punch_mu=mu;}
}
extern "C" int sf28_punch_impulses(Grid* g,double* out){
    if(out)std::copy(g->punch_impulses.begin(),g->punch_impulses.end(),out);
    return int(g->punch_impulses.size());
}
extern "C" void sf28_set_sole_sdf(Grid*g,const float*values,const int*size,const double*origin,double pitch,double mu){
    g->sole.field=values;if(!values)return;
    for(int a=0;a<3;a++)g->sole.dims[a]=size[a];
    g->sole.lower=rd(origin);g->sole.pitch=pitch;g->sole.mu=mu;
}
extern "C" void sf28_sole_pose(Grid*g,const double*center,const double*rotation,const double*v,const double*w){
    g->sole.center=rd(center);std::copy(rotation,rotation+9,g->sole.R);
    g->sole.velocity=rd(v);g->sole.omega=rd(w);
}
extern "C" int sf28_sole_map(Grid*g,double*out){
    if(out)std::copy(g->sole_map.begin(),g->sole_map.end(),out);
    return int(g->sole_map.size());
}
extern "C" void sf28_destroy(Grid*g){delete g;}
extern "C" int sf28_stencil(Grid*g,int n,const double*x,double h,const double*phase,int32_t*ids) {
    if(n<1||h<=0)return -1;g->n=n;g->h=h;g->shape.resize(n);
    int hi[3];for(int a=0;a<3;a++){g->lo[a]=INT32_MAX;hi[a]=INT32_MIN;}
    for(int p=0;p<n;p++)for(int a=0;a<3;a++){
        double q=x[3*p+a]/h-phase[a];if(!std::isfinite(q)||std::abs(q)>1e8)return -2;
        int l=(int)std::floor(q-.5);g->lo[a]=std::min(g->lo[a],l);hi[a]=std::max(hi[a],l+2);}
    int64_t count=1;for(int a=0;a<3;a++){g->dim[a]=hi[a]-g->lo[a]+1;count*=g->dim[a];}
    if(count>3000000)return -3;
    for(int p=0;p<n;p++){
        int base[3];double w[3][3],d[3][3],frac[3];V xp=rd(x+3*p);
        for(int a=0;a<3;a++){double q=xp[a]/h-phase[a];base[a]=std::floor(q-.5);frac[a]=q-base[a];moments(frac[a],w[a],d[a]);}
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++){
            int id=((base[0]+i-g->lo[0])*g->dim[1]+base[1]+j-g->lo[1])*g->dim[2]+base[2]+k-g->lo[2];int t=9*i+3*j+k;
            g->shape[p][t]={id,-1,w[0][i]*w[1][j]*w[2][k],{(i-frac[0])*h,(j-frac[1])*h,(k-frac[2])*h},
                {d[0][i]*w[1][j]*w[2][k]/h,w[0][i]*d[1][j]*w[2][k]/h,w[0][i]*w[1][j]*d[2][k]/h}};
            ids[p*27+t]=g->shape[p][t].w>1.e-25?id:-1;
        }
    }
    return (int)count;
}
extern "C" int sf28_push(Grid*g,double dt,const double*X,double*x,double*v,double*C,double*F,const double*tau,
    const double*m,const double*V0,const double*half,const int32_t* label,const int32_t* comp,
    const double*force,const double*grip,const double*plane,double*sphere,const double*acc,
    int npair,const int32_t*pairs,const double*pairX,const double*pairN,double friction,int nit,double flip,int contact_mode,double*out) {
    if(dt<=0)return -1;std::fill(out,out+96,0.);int n=g->n;double h=g->h;V gravity=rd(acc);
    auto t0=Clock::now();
    g->primary.assign(g->dim[0]*g->dim[1]*g->dim[2],-1);auto&nodes=g->nodes;nodes.clear();std::unordered_map<uint64_t,int> more;
    double scalarMass=0;V kinBeforeMom;std::unordered_map<int,std::vector<int>> splitMarkers;
    for(int p=0;p<n;p++){
        V xp=rd(x+3*p),vp=rd(v+3*p),forceP=rd(force+3*p)+gravity*m[p];const auto*cp=C+9*p;
        bool imposed=std::isfinite(grip[3*p]);scalarMass+=m[p];out[0]+=.5*m[p]*(dot(vp,vp)+.25*h*h*frob(cp));
        for(int k=0;k<27;k++){
            auto&q=g->shape[p][k];if(q.w<=1.e-25){q.field=-1;continue;}
            int base=g->primary[q.id];int grp=label?label[27*p+k]:0;int fi=base;
            if(fi>=0 && nodes[fi].label!=grp){uint64_t key=(uint64_t(uint32_t(q.id))<<32)|uint32_t(grp);
                auto it=more.find(key);if(it==more.end()){fi=nodes.size();more[key]=fi;}else fi=it->second;}
            if(base<0){fi=nodes.size();g->primary[q.id]=fi;}
            if(fi==(int)nodes.size()){Node nd;nd.id=q.id;nd.label=grp;nd.pos=xp+q.R;nodes.push_back(nd);}
            q.field=fi;auto&nd=nodes[fi];double mw=m[p]*q.w;nd.m+=mw;nd.u+= (vp+mv(cp,q.R))*mw;
            nd.fp+=mv(tau+9*p,q.grad)*(-V0[p]);nd.fb+=forceP*q.w;
            if(imposed){nd.grip_m+=mw;nd.imposed+=rd(grip+3*p)*mw;}
        }
    }
    out[8]=nodes.size();out[9]=more.size();
    for(auto&nd:nodes){nd.u=nd.u*(1/nd.m);nd.u0=nd.u;out[1]+=.5*nd.m*dot(nd.u,nd.u);out[10]+=nd.m;
        nd.u+=(nd.fp+nd.fb)*(dt/nd.m);}
    out[10]-=scalarMass;out[11]=elapsed(t0);
    auto tContact=Clock::now();std::vector<Constraint> constraints;int body=-1;
    if(sphere){
        body=nodes.size();Node b;b.pos=rd(sphere);b.u0=rd(sphere+3);b.u=b.u0+gravity*dt;b.m=sphere[6];nodes.push_back(b);
    }
    auto addcon=[&](Constraint& c){
        double inv=0;for(int j=0;j<c.count;j++)inv+=c.coeff[j]*c.coeff[j]/nodes[c.id[j]].m;c.inv=inv;
        if(inv>1e-12)constraints.push_back(c);
    };
    std::vector<V> carrier;
    if(flip && (contact_mode&1) && (sphere || g->sole.field || g->punch_active || std::isfinite(plane[3]) || npair || !more.empty())){
        carrier.resize(n);
        for(int p=0;p<n;p++){
            V resolved;
            for(const auto&q:g->shape[p])if(q.field>=0)resolved+=nodes[q.field].u0*q.w;
            carrier[p]=(rd(v+3*p)-resolved)*flip;
        }
    }
    // Paired crack lips share a reference point, but are transported by distinct affine maps.
    for(int j=0;j<npair;j++){
        int a=pairs[2*j],b=pairs[2*j+1];
        if(comp[a]==comp[b]){
            bool discontinuity=false;
            for(const auto &qa:g->shape[a])for(const auto &qb:g->shape[b])
                if(qa.field>=0 && qb.field>=0 && qa.id==qb.id && qa.field!=qb.field)discontinuity=true;
            if(!discontinuity)continue;
        }
        V Q=rd(pairX+3*j),N=rd(pairN+3*j);
        V da=mv(F+9*a,Q-rd(X+3*a)),db=mv(F+9*b,Q-rd(X+3*b));V fa=rd(x+3*a)+da,fb=rd(x+3*b)+db;
        auto covector=[&](int p){const double*A=F+9*p;return (cross(col(A,1),col(A,2))*N.x+cross(col(A,2),col(A,0))*N.y+cross(col(A,0),col(A,1))*N.z)*(1/det(A));};
        V normal=covector(a)+covector(b);double nn=norm(normal);if(nn<1e-10)continue;normal=normal*(1/nn);
        V diff=fb-fa;double gap=dot(diff,normal);
        // A material trace is finite. After tangential separation, remote
        // extrapolations cannot mediate contact. Unrelated impacts are handled below.
        if(norm(diff-normal*gap)>1.8*std::cbrt(std::max(V0[a],V0[b])))continue;
        if(gap>h*.15)continue;
        // A broken reference bond is an identity for the two original lips.
        // Once components separate it no longer identifies today's contact pair.
        out[74]=std::max(out[74],-gap);
        if((contact_mode&2) && comp[a]!=comp[b])continue;
        // Apply the action and its reaction at the same spatial point so that
        // a tangentially sliding pair cannot generate a spurious force couple.
        V common=(fa+fb)*.5;
        Constraint c;c.n=normal;c.gap=gap;c.mu=friction;
        if(!carrier.empty())c.carrier=carrier[b]-carrier[a];
        trace(c,g->shape[a],common-rd(x+3*a),-1);
        trace(c,g->shape[b],common-rd(x+3*b),1);
        out[21]=std::max(out[21],-gap);out[62]=std::max(out[62],-gap);addcon(c);
    }
    bool bed=std::isfinite(plane[3]);double surfaceEps=1e-11;V normalBed=rd(plane);
    if(g->punch_active)g->punch_impulses.assign(n,0.);
    if(g->sole.field)g->sole_map.assign(size_t(n)*8,0.);
    for(int p=0;p<n;p++)if(sphere||bed||g->punch_active||g->sole.field){
        V xp=rd(x+3*p),hp=rd(half+3*p);const double*A=F+9*p;
        V e[3]={col(A,0)*hp.x,col(A,1)*hp.y,col(A,2)*hp.z};
        if(bed){V off;for(auto axis:e){double d=dot(axis,normalBed);if(std::abs(d)>surfaceEps*norm(axis))off+=axis*(d>0?-1:1);}
            double gap=dot(xp+off,normalBed)-plane[3];if(gap<.3*h){Constraint c;c.n=normalBed;c.gap=gap;c.mu=plane[4];c.mode=1;
                if(!carrier.empty())c.carrier=carrier[p];
                trace(c,g->shape[p],off,1);out[22]=std::max(out[22],-gap);addcon(c);}}
        if(g->sole.field){
            auto &sole=g->sole; V q=sole.local(xp); double radii=norm(e[0])+norm(e[1])+norm(e[2]);
            bool near=true;
            for(int a=0;a<3;a++)near &= q[a]>=sole.lower[a]-radii && q[a]<=sole.lower[a]+(sole.dims[a]-1)*sole.pitch+radii;
            if(near){
                V gnormal; double center_gap;
                // A trilinear voxel field is only approximately 1-Lipschitz near corners.
                if(!sole.sample(q,center_gap,gnormal)||center_gap<1.75*radii+.3*h){
                    double gap=std::numeric_limits<double>::infinity();V off,normal;
                    for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
                        V o=e[0]*i+e[1]*j+e[2]*k,normWorld;double d;
                        if(!sole.sample(sole.local(xp+o),d,normWorld))continue;
                        if(d>gap+1e-12 || (std::abs(d-gap)<=1e-12 && norm(o)>=norm(off)))continue;
                        gap=d;normal=normWorld;off=o;
                    }
                    if(gap<.3*h){
                        Constraint c;c.n=normal;c.gap=gap;c.mode=2;c.sole_particle=p;c.mu=sole.mu;
                        c.sole_point=xp+off-normal*gap;
                        c.carrier=(sole.velocity+cross(sole.omega,c.sole_point-sole.center))*(-1);
                        if(!carrier.empty())c.carrier+=carrier[p];
                        trace(c,g->shape[p],off,1);out[23]=std::max(out[23],-gap);addcon(c);
                    }
                }
            }
        }
        if(g->punch_active){
            // Signed distance of the parcel centre to the closed finite cylinder.
            V r=xp-g->punch_bottom;
            double radial=std::hypot(r.x,r.y),dr=radial-g->punch_radius;
            double dz=std::abs(r.z-.5*g->punch_height)-.5*g->punch_height;
            double outer=std::hypot(std::max(0.,dr),std::max(0.,dz));
            double sd=outer+std::min(0.,std::max(dr,dz));
            if(sd<norm(e[0])+norm(e[1])+norm(e[2])+.3*h){
                // Search the parcel surface itself. Extrapolating a tangent
                // plane at its centre would create a false flat face at the rim.
                double gap=std::numeric_limits<double>::infinity();V off,normal;
                for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
                    if(!i&&!j&&!k)continue;
                    V q=e[0]*i+e[1]*j+e[2]*k,pt=r+q;
                    double rxy=std::hypot(pt.x,pt.y),a=rxy-g->punch_radius;
                    double b=std::abs(pt.z-.5*g->punch_height)-.5*g->punch_height;
                    double outside=std::hypot(std::max(0.,a),std::max(0.,b));
                    double signed_gap=outside+std::min(0.,std::max(a,b));
                    if(signed_gap>gap+1e-12 || (std::abs(signed_gap-gap)<=1e-12 && norm(q)>=norm(off)))continue;
                    V nr=rxy>0?V{pt.x/rxy,pt.y/rxy,0}:V{1,0,0};
                    V nz={0,0,pt.z>.5*g->punch_height?1.:-1.};
                    normal=(a>0&&b>0)?(nr*a+nz*b)*(1/outside):(a>b?nr:nz);
                    gap=signed_gap;off=q;
                }
                if(gap<.3*h){
                    Constraint c;c.n=normal;c.gap=gap;c.mode=2;c.punch_particle=p;c.mu=g->punch_mu;
                    c.carrier=g->punch_velocity*(-1);if(!carrier.empty())c.carrier+=carrier[p];
                    trace(c,g->shape[p],off,1);out[23]=std::max(out[23],-gap);addcon(c);
                }
            }
        }
        if(sphere){V center=rd(sphere),r=xp-center;double radius=sphere[7];
            if(norm(r)>radius+norm(e[0])+norm(e[1])+norm(e[2])+.3*h)continue;
            // Closest point on the actual deformed material parallelepiped.
            double u[3]={0,0,0};for(int it=0;it<12;it++)for(int a=0;a<3;a++){
                double vnew=std::clamp(u[a]-dot(r,e[a])/dot(e[a],e[a]),-1.,1.);r+=e[a]*(vnew-u[a]);u[a]=vnew;}
            double d=norm(r),gap=d-radius;if(gap>.3*h)continue;if(d<1e-15)return -5;
            Constraint c;c.n=r*(1/d);c.gap=gap;c.mode=2;V off=r+center-xp;
            if(!carrier.empty())c.carrier=carrier[p];
            trace(c,g->shape[p],off,1);c.add(body,-1);out[23]=std::max(out[23],-gap);addcon(c);}
    }
    // Previously disconnected pieces may make new contacts away from their original lips.
    // Broadphase bins are occupied background nodes with more than one velocity field.
    if(!more.empty()){
        std::unordered_set<int> shared;for(auto&item:more)shared.insert(int(item.first>>32));out[37]=shared.size();
        for(int p=0;p<n;p++)for(auto&q:g->shape[p])if(q.field>=0&&shared.count(q.id))splitMarkers[q.id].push_back(p);
        std::unordered_set<uint64_t> done;
        for(auto&bin:splitMarkers){auto&part=bin.second;for(size_t i=0;i<part.size();i++)for(size_t j=i+1;j<part.size();j++){
            int a=part[i],b=part[j];if(comp[a]==comp[b])continue;
            auto key=(uint64_t(uint32_t(a))<<32)|uint32_t(b);if(!done.insert(key).second)continue;
            V ab=rd(x+3*b)-rd(x+3*a);
            V ea[3],eb[3];double radius=0;for(int k=0;k<3;k++){ea[k]=col(F+9*a,k)*half[3*a+k];eb[k]=col(F+9*b,k)*half[3*b+k];radius+=norm(ea[k])+norm(eb[k]);}
            if(norm(ab)>radius+.15*h)continue;
            V axis{};double gap=-1.e99;bool outside=false;
            auto sat=[&](V u){double l=norm(u);if(l<1e-16)return;u=u*(1/l);if(dot(ab,u)<0)u=u*(-1);
                double g=dot(ab,u);for(int k=0;k<3;k++)g-=std::abs(dot(ea[k],u))+std::abs(dot(eb[k],u));
                if(g>gap){gap=g;axis=u;}if(g>.15*h)outside=true;};
            for(int k=0;k<3&&!outside;k++){sat(cross(ea[(k+1)%3],ea[(k+2)%3]));sat(cross(eb[(k+1)%3],eb[(k+2)%3]));}
            for(int l=0;l<3&&!outside;l++)for(int k=0;k<3&&!outside;k++)sat(cross(ea[k],eb[l]));
            if(outside)continue;
            if(contact_mode&2){
                // The tangent projection of two bricks which meet only on a
                // grid-aligned corner/edge has zero area. Such a pair must not
                // impose a second, tangential normal on a flat sliding interface.
                auto tangent=[&](V e){
                    V u=cross(axis,e);double l=norm(u);if(l<1.e-15)return;u=u*(1/l);
                    double width=-std::abs(dot(ab,u));
                    for(int k=0;k<3;k++)width+=std::abs(dot(ea[k],u))+std::abs(dot(eb[k],u));
                    if(width<=1.e-9*h)outside=true;
                };
                for(int k=0;k<3&&!outside;k++){tangent(ea[k]);tangent(eb[k]);}
                if(outside)continue;
            }
            V faceA=rd(x+3*a),faceB=rd(x+3*b);
            for(int k=0;k<3;k++){double u=dot(ea[k],axis),w=dot(eb[k],axis);
                if(std::abs(u)>surfaceEps*norm(ea[k]))faceA+=ea[k]*(u>0?1:-1);
                if(std::abs(w)>surfaceEps*norm(eb[k]))faceB+=eb[k]*(w>0?-1:1);}
            V common=(faceA+faceB)*.5;
            Constraint c;c.parcel_pair=true;c.n=axis;c.gap=gap;c.mu=friction;trace(c,g->shape[a],common-rd(x+3*a),-1);trace(c,g->shape[b],common-rd(x+3*b),1);
            if(!carrier.empty())c.carrier=carrier[b]-carrier[a];
            out[21]=std::max(out[21],-gap);out[63]=std::max(out[63],-gap);addcon(c);
        }}
    }
    for(auto&nd:nodes)if(nd.grip_m>0){V target=nd.imposed*(1/nd.grip_m);nd.Jg+=(target-nd.u)*nd.m;nd.u=target;}
    for(int it=0;it<nit&&!constraints.empty();it++){
        for(auto&c:constraints){
            V r=rel(c,nodes);double vn=dot(r,c.n),limit=-std::max(0.,c.gap)/dt;
            if((g->punch_active || g->sole.field) && c.mode!=0 && c.gap<0)limit=-.08*c.gap/dt;
            double jnew=std::max(0.,c.jn+(limit-vn)/c.inv),dj=jnew-c.jn;
            V tj=c.jt-(r-c.n*vn)*(1/c.inv);double cap=c.mu*jnew,l=norm(tj);if(l>cap)tj=tj*(cap/l);
            V impulse=c.n*dj+tj-c.jt;
            out[68+c.mode]+=dot(r-c.carrier,impulse)+.5*c.inv*dot(impulse,impulse);
            out[71+c.mode]+=dot(c.carrier,impulse);
            apply(c,nodes,c.n*dj,tj-c.jt);c.jt=tj;c.jn=jnew;
        }
        for(auto&nd:nodes)if(nd.grip_m>0){V target=nd.imposed*(1/nd.grip_m);nd.Jg+=(target-nd.u)*nd.m;nd.u=target;}
    }
    for(auto&c:constraints)if(c.jn>0){if(c.sole_particle>=0){
        double *m=&g->sole_map[size_t(c.sole_particle)*8];V impulse=c.n*c.jn+c.jt;
        m[0]=c.jn;wr(m+1,impulse);wr(m+4,c.sole_point);m[7]=norm(c.jt);
    }if(c.punch_particle>=0)g->punch_impulses[c.punch_particle]+=c.jn;out[24+c.mode]+=c.jn;out[27+c.mode]+=norm(c.jt);out[34+c.mode]++;if(c.mode==0){out[c.parcel_pair?65:64]++;out[c.parcel_pair?67:66]+=c.jn;}}
    if(sphere){auto&nd=nodes[body];V mid=(nd.u+nd.u0)*.5;out[31]=dot(nd.Js,mid);out[33]=dot(gravity*nd.m*dt,mid);
        wr(out+76,nd.Js);wr(sphere,nd.pos+nd.u*dt);wr(sphere+3,nd.u);nodes.pop_back();}
    V gripJ,bedJ,loadJ,toolJ,torque,toolT,internalT;for(auto&nd:nodes){
        out[2]+=.5*nd.m*dot(nd.u,nd.u);V mid=(nd.u+nd.u0)*.5;
        out[12]+=dot(nd.fp,mid)*dt;out[13]+=dot(nd.fb,mid)*dt;out[14]+=dot(nd.Jg,mid);
        out[15]+=dot(nd.Jn,mid);out[16]+=dot(nd.Jf,mid);out[17]+=dot(nd.Jb,mid);out[18]+=dot(nd.Js,mid);
        gripJ+=nd.Jg;bedJ+=nd.Jb;toolJ+=nd.Js;loadJ+=nd.fb*dt;
        torque+=cross(nd.pos,nd.Jg+nd.Jb+nd.Js+nd.fb*dt);toolT+=cross(nd.pos,nd.Js);internalT+=cross(nd.pos,nd.Jn+nd.Jf+nd.fp*dt);
    }
    wr(out+40,gripJ);wr(out+43,bedJ);wr(out+46,loadJ);wr(out+49,toolJ);wr(out+52,torque);wr(out+55,toolT);wr(out+58,internalT);out[19]=elapsed(tContact);
    auto tx=Clock::now();
    for(int p=0;p<n;p++){V vp;double cp[9]={},L[9]={};
        if(flip){vp=rd(v+3*p)*flip;for(int j=0;j<9;j++)cp[j]=flip*C[9*p+j];}
        for(auto&q:g->shape[p])if(q.field>=0){
        auto&nd=nodes[q.field];V transport=nd.u-nd.u0*flip;vp+=transport*q.w;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            cp[3*i+j]+=transport[i]*q.R[j]*q.w*(4/(h*h));L[3*i+j]+=nd.u[i]*q.grad[j];}}
        if(!advanceF(F+9*p,L,dt))return -6;
        wr(x+3*p,rd(x+3*p)+vp*dt);wr(v+3*p,vp);std::copy(cp,cp+9,C+9*p);
        out[3]+=.5*m[p]*(dot(vp,vp)+.25*h*h*frob(cp));}
    out[20]=elapsed(tx);return 0;
}
extern "C" int sf28_dump(Grid*g,double*values,int32_t*labels) {
    if(!values)return int(g->nodes.size());
    for(size_t j=0;j<g->nodes.size();j++){auto&nd=g->nodes[j];double*r=values+13*j;
        wr(r,nd.pos);r[3]=nd.m;wr(r+4,nd.u);wr(r+7,nd.fp);wr(r+10,nd.fb);labels[2*j]=nd.id;labels[2*j+1]=nd.label;}
    return (int)g->nodes.size();
}

