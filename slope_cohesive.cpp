// Extruded plane-strain triangles, quadrature-based cohesive faces, unilateral contact.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
struct V { double x,z;
    V operator+(V b)const{return{x+b.x,z+b.z};}
    V operator-(V b)const{return{x-b.x,z-b.z};}
    V operator*(double a)const{return{x*a,z*a};}
    V& operator+=(V b){x+=b.x;z+=b.z;return *this;}
    double dot(V b)const{return x*b.x+z*b.z;}
    double len()const{return std::hypot(x,z);}
};
static V normal(V t){return {t.z,-t.x};}
static double cross(V a,V b){return a.x*b.z-a.z*b.x;}
// Green elastic unloading with irreversible linear traction softening. q is metres.
extern "C" void cohesive_law(double q,double peak,double k,double ft,double gc,double* out){
    const double start=ft/k, end=2.*gc/ft, h=std::max(peak,q);
    double f=std::clamp((h-start)/(end-start),0.,1.);
    const double d=h>=end?1.:(h>start?end*f/h:0.);
    out[0]=d;out[1]=(1.-d)*k*q;out[2]=gc*f;out[3]=h;
}
struct Feature {int a,b;double wa,wb;};
static Feature support(const V*x,const int*q,V n,V t,double target,double sign){
    int a=q[0],b=a;double mx=sign*x[a].dot(n);
    for(int i=1;i<4;i++){double s=sign*x[q[i]].dot(n);if(s>mx){mx=s;a=q[i];}}
    b=a;
    // Select the two endpoints only when this is genuinely face-to-face contact.
    const double tolerance=64*std::numeric_limits<double>::epsilon()*(1.+std::abs(mx));
    for(int i=0;i<4;i++)if(q[i]!=a && mx-sign*x[q[i]].dot(n)<tolerance){b=q[i];break;}
    const double span=(x[b]-x[a]).dot(t);
    if(a==b||std::abs(span)<1.e-15)return {a,a,1,0};
    double wb=std::clamp((target-x[a].dot(t))/span,0.,1.);
    return {a,b,1.-wb,wb};
}
static bool collision(V*x,V*v,const double*m,const int*a,const int*b,double mu,double*s,int mode){
    V ca{},cb{};
    for(int j=0;j<4;j++){ca+=x[a[j]]*.25;cb+=x[b[j]]*.25;}
    double depth=1.e99;V n{};
    for(int face=0;face<8;face++){
        const int*q=face<4?a:b; int i=face%4;
        V d=x[q[(i+1)%4]]-x[q[i]];double norm=d.len();if(norm<=1.e-12)return false;
        V axis=normal(d)*(1/norm);if((cb-ca).dot(axis)<0)axis=axis*(-1.);
        double am=-1.e99,bm=1.e99;
        for(int j=0;j<4;j++){am=std::max(am,x[a[j]].dot(axis));bm=std::min(bm,x[b[j]].dot(axis));}
        if(am-bm < -1.e-12)return false;
        if(am-bm<depth){depth=am-bm;n=axis;}
    }
    if(!mode){s[10]=std::max(s[10],depth);return true;}
    if(mode==1)s[9]=std::max(s[9],depth);
    V tangent={-n.z,n.x};
    double amin=1e99,amax=-1e99,bmin=1e99,bmax=-1e99;
    for(int j=0;j<4;j++){double u=x[a[j]].dot(tangent),w=x[b[j]].dot(tangent);
        amin=std::min(amin,u);amax=std::max(amax,u);bmin=std::min(bmin,w);bmax=std::max(bmax,w);}
    const double mid=.5*(std::max(amin,bmin)+std::min(amax,bmax));
    const Feature fa=support(x,a,n,tangent,mid,1.),fb=support(x,b,n,tangent,mid,-1.);
    int ids[4]={fa.a,fa.b,fb.a,fb.b};
    double w[4]={-fa.wa,-fa.wb,fb.wa,fb.wb},inv=0;V rel{};
    for(int j=0;j<4;j++){inv+=w[j]*w[j]/m[ids[j]];rel+=v[ids[j]]*w[j];}
    double jn=std::max(0.,-rel.dot(n)/inv);
    double jt=std::clamp(-rel.dot(tangent)/inv,-mu*jn,mu*jn);
    V impulse=n*jn+tangent*jt;
    s[6]+=std::max(0.,-impulse.dot(rel)-.5*inv*impulse.dot(impulse));
    s[11]+=jn;s[12]+=std::abs(jt);s[13]+=(jn>0);
    for(int j=0;j<4;j++){if(mode==1)x[ids[j]]+=n*(std::max(0.,depth)*w[j]/(inv*m[ids[j]]));
        v[ids[j]]+=impulse*(w[j]/m[ids[j]]);}
    return true;
}
// Conservative broad phase. Original ordered SAT calls, including self-contact
// of distant still-connected strips, are preserved for every possible overlap.
// Contact projection can move several cells at once, so immediately refresh the
// envelopes of BOTH strips before testing the next candidate.
struct Box {double lo_x,hi_x,lo_z,hi_z;};
static Box bounds(const V*x,const int*q){
    Box b={x[*q].x,x[*q].x,x[*q].z,x[*q].z};
    for(int j=1;j<4;j++){
        const V p=x[q[j]];
        b.lo_x=std::min(b.lo_x,p.x);b.hi_x=std::max(b.hi_x,p.x);
        b.lo_z=std::min(b.lo_z,p.z);b.hi_z=std::max(b.hi_z,p.z);
    }
    return b;
}
static bool separated(Box a,Box b){
    constexpr double margin=1.e-9;
    return a.hi_x+margin<b.lo_x||b.hi_x+margin<a.lo_x||
           a.hi_z+margin<b.lo_z||b.hi_z+margin<a.lo_z;
}
struct ContactPairs{
    int nx,nz;const int*quad;std::vector<Box> cell,strip;
    ContactPairs(int nx,int nz,const int*quad):nx(nx),nz(nz),quad(quad),cell(nx*nz),strip(nx){}
    void refresh(int a,const V*x){
        Box b=bounds(x,quad+4*(a*nz));cell[a*nz]=b;
        for(int j=1;j<nz;j++){
            Box c=bounds(x,quad+4*(a*nz+j));cell[a*nz+j]=c;
            b.lo_x=std::min(b.lo_x,c.lo_x);b.hi_x=std::max(b.hi_x,c.hi_x);
            b.lo_z=std::min(b.lo_z,c.lo_z);b.hi_z=std::max(b.hi_z,c.hi_z);
        }
        strip[a]=b;
    }
    bool visit(V*x,V*v,const double*m,const unsigned char*tied,double mu,double*ledger,int mode){
        for(int a=0;a<nx;a++)refresh(a,x);
        bool hit=false;
        for(int a=0;a<nx*nz;a++){
            int ia=a/nz;
            for(int ib=ia+1;ib<nx;ib++){
                if((ib==ia+1 && tied[ia]) || separated(cell[a],strip[ib]))continue;
                for(int b=ib*nz;b<(ib+1)*nz;b++){
                    if(separated(cell[a],cell[b]))continue;
                    if(collision(x,v,m,quad+4*a,quad+4*b,mu,ledger,mode)){
                        hit=true;
                        if(mode==1){refresh(ia,x);refresh(ib,x);}
                    }
                }
            }
        }
        return hit;
    }
};
// Stored energy for fixed internal state. Re-evaluate only when a geometric
// correction took place. This does not enter forces, projection, or the history.
static double stored(const V*x,int nt,const int*tri,const double*prop,const double*plastic,
    int ne,const int*edge,const int*orient,const double*ep,const double*damage,const double*broken){
    double energy=0.;
    for(int e=0;e<nt;e++){
        const int*id=tri+3*e;const double*q=prop+10*e;
        V ab=x[id[1]]-x[id[0]],ac=x[id[2]]-x[id[0]];
        V f0=ab*q[0]+ac*q[2],f1=ab*q[1]+ac*q[3];
        const double J=cross(f0,f1),ev=std::log(J)+plastic[e];
        energy+=q[4]*(.5*q[5]*((f0.dot(f0)+f1.dot(f1))/J-2.)+.5*q[6]*ev*ev);
    }
    for(int e=0;e<ne;e++)if(broken[e]<0){
        const double*q=ep+5*e;const int*o=orient+4*e;
        V t=x[o[1]]-x[o[0]]+x[o[3]]-x[o[2]],gap=x[edge[2*e+1]]-x[edge[2*e]];
        double neg=std::min(0.,gap.dot(normal(t))/t.len());
        energy+=.5*q[3]*q[0]*((1.-damage[e])*gap.dot(gap)+damage[e]*neg*neg);
    }
    return energy;
}
// ledger 0:2 ground impulse,2 floor diss,3 bulk viscosity,4 crush diss,
// 5 cohesive fracture,6 pair diss,7 cohesive viscosity,8 max bed pre,
// 9 max pair pre,10 max pair post,11-13 pair impulse/count,14:16 drive impulse,
// 16 external drive work,17+18 latest bulk/cohesive elastic energy,19 minimum J,
// 20 ground residual penetration,21 gravitational work (position path).
extern "C" int evolve(int n,V*x,V*v,const double*m,int nt,const int*tri,const double*prop,double*plastic,
    int ne,const int*edge,const int*orient,const double*ep,double*peak,double*damage,double*broken,
    int nx,int nz,const int*quad,double t0,double dt,int steps,V gravity,int bed,double slope,double toe,double friction,
    const unsigned char*drive,const V*target,double*ledger){
    std::vector<V> force(n),old(n),free(n);
    ContactPairs pairs(nx,nz,quad);
    std::vector<unsigned char> tied(std::max(1,nx-1));
    const V normals[2]={{slope/std::hypot(1.,slope),1./std::hypot(1.,slope)},{0,1}};
    const V plane[2]={{toe,0},{0,0}};
    for(int step=0;step<steps;step++){
        std::fill(force.begin(),force.end(),V{});std::fill(tied.begin(),tied.end(),0);
        double Wb=0,Wi=0;
        for(int e=0;e<nt;e++){
            const int*id=tri+3*e;const double*q=prop+10*e;
            // q: inverse reference edge matrix (row major), reference volume, mu, K_2D, viscosity, cap, hardening.
            V ab=x[id[1]]-x[id[0]],ac=x[id[2]]-x[id[0]],du=v[id[1]]-v[id[0]],dw=v[id[2]]-v[id[0]];
            V f0=ab*q[0]+ac*q[2],f1=ab*q[1]+ac*q[3], u0=du*q[0]+dw*q[2],u1=du*q[1]+dw*q[3];
            double J=cross(f0,f1);
            if(!(J>0.)||!std::isfinite(J))return 1;
            ledger[19]=std::min(ledger[19],J);
            V it0={f1.z/J,-f1.x/J},it1={-f0.z/J,f0.x/J};
            double lj=std::log(J),evol=lj+plastic[e];
            double excess=-(q[6]*evol)-J*(q[8]+q[9]*plastic[e]);
            if(excess>0){
                const double dp=excess/(q[6]+J*q[9]);plastic[e]+=dp;
                ledger[4]+=.5*q[4]*q[6]*(evol*evol-(evol+dp)*(evol+dp));evol+=dp;
            }
            const double i1=f0.dot(f0)+f1.dot(f1);
            const double coeff=q[6]*evol-.5*q[5]*i1/J;
            V p0=f0*(q[5]/J)+it0*coeff,p1=f1*(q[5]/J)+it1*coeff;
            Wb+=q[4]*(.5*q[5]*(i1/J-2)+.5*q[6]*evol*evol);
            // Symmetric spatial rate; rigid rotation is undamped.
            const double dxx=u0.x*it0.x+u1.x*it1.x,dzz=u0.z*it0.z+u1.z*it1.z;
            const double dxz=.5*(u0.x*it0.z+u1.x*it1.z+u0.z*it0.x+u1.z*it1.x);
            const double eta=q[7];ledger[3]+=dt*q[4]*J*eta*(dxx*dxx+dzz*dzz+2*dxz*dxz);
            p0+=V{dxx*it0.x+dxz*it0.z,dxz*it0.x+dzz*it0.z}*(eta*J);
            p1+=V{dxx*it1.x+dxz*it1.z,dxz*it1.x+dzz*it1.z}*(eta*J);
            V fb=(p0*q[0]+p1*q[1])*(-q[4]),fc=(p0*q[2]+p1*q[3])*(-q[4]);
            force[id[1]]+=fb;force[id[2]]+=fc;force[id[0]]+=(fb+fc)*(-1.);
        }
        for(int e=0;e<ne;e++){
            const double*q=ep+5*e;int a=edge[2*e],b=edge[2*e+1];const int*o=orient+4*e;
            V tang=(x[o[1]]-x[o[0]]+x[o[3]]-x[o[2]]);
            V nn=normal(tang)*(1./tang.len());
            V gap=x[b]-x[a],dv=v[b]-v[a];double gn=gap.dot(nn);
            V positive=gap-nn*std::min(0.,gn);
            double delta=positive.len(),oldpeak=peak[e],out[4];
            cohesive_law(delta,oldpeak,q[0],q[1],q[2],out);
            const double begin=q[1]/q[0],end=2*q[2]/q[1];
            double oldwork=q[2]*std::clamp((oldpeak-begin)/(end-begin),0.,1.);
            ledger[5]+=(out[2]-oldwork)*q[3];
            peak[e]=out[3];damage[e]=out[0];
            if(out[0]>=1. && broken[e]<0.)broken[e]=t0+step*dt;
            if(damage[e]<1.)tied[e/(nz+1)]=1;
            if(broken[e]>=0)continue;
            double intact=1.-damage[e];
            V traction=positive*(intact*q[0])+nn*(q[0]*std::min(0.,gn))+dv*(q[4]*intact);
            force[a]+=traction*q[3];force[b]+=traction*(-q[3]);
            ledger[7]+=q[4]*intact*q[3]*dv.dot(dv)*dt;
            Wi+=.5*q[3]*q[0]*(intact*delta*delta+std::min(0.,gn)*std::min(0.,gn));
        }
        for(int i=0;i<n;i++){
            old[i]=x[i];v[i]+=(gravity+force[i]*(1./m[i]))*dt;
            if(drive[i]){
                const V impulse=(target[i]-v[i])*m[i];ledger[14]+=impulse.x;ledger[15]+=impulse.z;
                ledger[16]+=.5*(target[i]+v[i]).dot(impulse);v[i]=target[i];
            }
            // An already supported node must move with the velocity after the
            // no-bounce impulse. A new crossing from flight is handled below.
            if(bed)for(int side=0;side<2;side++){
                const V nn=normals[side];const double vn=v[i].dot(nn);
                if((x[i]-plane[side]).dot(nn)>1.e-12 || vn>=0)continue;
                V vt=v[i]-nn*vn;
                V impulse=nn*(-vn*m[i])+vt*(-m[i]*std::min(1.,-friction*vn/std::max(vt.len(),1.e-30)));
                ledger[0]+=impulse.x;ledger[1]+=impulse.z;
                ledger[2]+=-impulse.dot(v[i])-.5*impulse.dot(impulse)/m[i];v[i]+=impulse*(1./m[i]);
            }
            }
        // Solve persistent contact velocities before advection so a static stack
        // does not repeatedly penetrate and receive elastic energy from projection.
        for(int pass=0;pass<3;pass++){
            bool active=pairs.visit(x,v,m,tied.data(),friction,ledger,2);
            if(!active)break;
        }
        for(int i=0;i<n;i++){
            x[i]+=v[i]*dt;free[i]=x[i];
        }
        for(int pass=0;pass<5;pass++){
            // A completely failed site on a partially attached face carries only
            // unilateral contact. Fully released strips use the general polygon test.
            for(int e=0;e<ne;e++)if(broken[e]>=0 && tied[e/(nz+1)]){
                const int a=edge[2*e],b=edge[2*e+1];const int*o=orient+4*e;
                V tang=x[o[1]]-x[o[0]]+x[o[3]]-x[o[2]];
                V nn=normal(tang)*(1./tang.len());
                V gap=x[b]-x[a];double gn=gap.dot(nn);
                if(gn>=0)continue;
                double inv=1./m[a]+1./m[b];
                x[a]+=nn*(gn/(inv*m[a]));x[b]+=nn*(-gn/(inv*m[b]));
                const V rel=v[b]-v[a],tt={-nn.z,nn.x};
                const double jn=std::max(0.,-rel.dot(nn)/inv),jt=std::clamp(-rel.dot(tt)/inv,-friction*jn,friction*jn);
                V imp=nn*jn+tt*jt;
                v[a]+=imp*(-1./m[a]);v[b]+=imp*(1./m[b]);
                ledger[6]+=std::max(0.,-imp.dot(rel)-.5*inv*imp.dot(imp));
                ledger[11]+=jn;ledger[12]+=std::abs(jt);ledger[13]+=(jn>0);
            }
            if(bed)for(int i=0;i<n;i++)for(int side=0;side<2;side++){
                V nn=normals[side];const double phi=(x[i]-plane[side]).dot(nn);
                if(phi>=0)continue;
                const double vn=v[i].dot(nn);V vt=v[i]-nn*vn;
                ledger[8]=std::max(ledger[8],-phi);x[i]+=nn*(-phi);
                if(vn<0){
                    V impulse=nn*(-vn*m[i])+vt*(-m[i]*std::min(1.,-friction*vn/std::max(vt.len(),1.e-30)));
                    ledger[0]+=impulse.x;ledger[1]+=impulse.z;
                    ledger[2]+=-impulse.dot(v[i])-.5*impulse.dot(impulse)/m[i];v[i]+=impulse*(1./m[i]);
                }
            }
            bool encountered=pairs.visit(x,v,m,tied.data(),friction,ledger,1);
            if(!encountered)break;
        }
        pairs.visit(x,v,m,tied.data(),friction,ledger,0);
        double geometric_offset=0.;
        for(int i=0;i<n;i++){
            const V correction=x[i]-free[i];
            geometric_offset+=std::abs(correction.x)+std::abs(correction.z);
            ledger[23]-=m[i]*gravity.dot(correction);
            ledger[21]+=m[i]*gravity.dot(x[i]-old[i]);
            if(bed)for(int side=0;side<2;side++)ledger[20]=std::max(ledger[20],-(x[i]-plane[side]).dot(normals[side]));
        }
        if(geometric_offset>1.e-15){
            ledger[22]+=stored(x,nt,tri,prop,plastic,ne,edge,orient,ep,damage,broken)-
                        stored(free.data(),nt,tri,prop,plastic,ne,edge,orient,ep,damage,broken);
        }
        ledger[17]=Wb;ledger[18]=Wi;
    }
    return 0;
}

