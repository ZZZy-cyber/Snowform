// Cohesive discrete snow. XPBD axial bonds and unilateral frictional contacts.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s) const {return {x*s,y*s,z*s};}
    V& operator+=(V b) {x+=b.x;y+=b.y;z+=b.z;return *this;}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
};
struct Bond {int a,b;double length,strength,lambda,peak;bool live;};
struct Contact {int a,b;double reach;bool closing;};
V tangential_correction(V delta,V normal,double limit) {
    V tangent=delta-normal*delta.dot(normal);
    return tangent*(-std::min(1.,limit/std::sqrt(tangent.dot(tangent)+1e-24)));
}
void bed_contact(V &x,V old,V normal,double gap,double mu) {
    if (gap>=0) return;
    x+=normal*(-gap)+tangential_correction(x-old,normal,-mu*gap);
}
// Split impulse: geometrical depenetration must never become outgoing momentum.
V arrest(V relative,V normal,double friction) {
    const double closing=-relative.dot(normal);
    if(closing<=0) return {0,0,0};
    return normal*closing+tangential_correction(relative,normal,friction*closing);
}

}

// One call per output interval. All state crossing the interface uses contiguous arrays.
static int advance(int n,double* positions,double* velocities,const double* inverse,
    const double* radius,const double* pinned_until,int nb,const int* edges,const double* lengths,
    const double* strains,unsigned char* alive,double time,double dt,int steps,int sweeps,
    double compliance,double gravity,double slope,double toe,double mu_slope,double mu_flat,double mu_pair, double* plastic, double* damage, const double* material,bool crushing=false) {
    std::vector<V> x(n),old(n),v(n);
    std::vector<double> w(n);
    for(int i=0;i<n;++i) {
        x[i]={positions[3*i],positions[3*i+1],positions[3*i+2]};
        v[i]={velocities[3*i],velocities[3*i+1],velocities[3*i+2]};
    }
    std::vector<Bond> bonds;
    for(int e=0;e<nb;++e) if(alive[e]) bonds.push_back({edges[2*e],edges[2*e+1],lengths[e],strains[e],0,0,true});
    std::vector<int> original;
    for(int e=0;e<nb;++e) if(alive[e]) original.push_back(e);
    const bool deform=plastic!=nullptr;
    const double largest_radius = *std::max_element(radius, radius+n);
    const double cell = 2.55 * largest_radius;
    double alpha=compliance/(dt*dt),nz=1/std::hypot(slope,1.);
    V slope_normal={slope*nz,0,nz}, flat_normal={0,0,1};
    std::vector<Contact> contacts; contacts.reserve(n*8);
    std::vector<int> head,next(n),bx(n),by(n),bz(n);
    for(int s=0;s<steps;++s) {
        V low=x[0],high=x[0];
        const double now=time+s*dt+1e-10;
        bool release_event=now<.5*dt;
        for(int i=0;i<n;++i) {
            w[i]=time+s*dt+1e-10>=pinned_until[i]?inverse[i]:0;
            release_event|=w[i]>0 && pinned_until[i]>now-dt && pinned_until[i]<=now;
            old[i]=x[i];
            if(w[i]) {v[i].z-=gravity*dt;x[i]+=v[i]*dt;} else v[i]={0,0,0};
            low={std::min(low.x,x[i].x),std::min(low.y,x[i].y),std::min(low.z,x[i].z)};
            high={std::max(high.x,x[i].x),std::max(high.y,x[i].y),std::max(high.z,x[i].z)};
        }
        int nx=int((high.x-low.x)/cell)+3,ny=int((high.y-low.y)/cell)+3,nzgrid=int((high.z-low.z)/cell)+3;
        if(static_cast<double>(nx)*ny*nzgrid>8e6) return 1;
        head.assign(nx*ny*nzgrid,-1);
        for(int i=0;i<n;++i) {
            bx[i]=1+int((x[i].x-low.x)/cell);by[i]=1+int((x[i].y-low.y)/cell);bz[i]=1+int((x[i].z-low.z)/cell);
            int k=(bx[i]*ny+by[i])*nzgrid+bz[i];next[i]=head[k];head[k]=i;
        }
        contacts.clear();
        for(int i=0;i<n;++i) for(int u=-1;u<=1;++u) for(int h=-1;h<=1;++h) for(int k=-1;k<=1;++k) {
            int j=head[((bx[i]+u)*ny+by[i]+h)*nzgrid+bz[i]+k];
            for(;j>=0;j=next[j]) if(j>i && w[i]+w[j]>0) {
                V d=x[j]-x[i];double reach=radius[i]+radius[j];
                if(d.dot(d)<1.36*reach*reach) contacts.push_back({i,j,reach,(v[j]-v[i]).dot(d)<=1e-12});
            }
        }
        if(deform && release_event) {
            // A porous support can initially contain overlapping parcel envelopes.
            // Translate both time levels together to resolve existing intersections.
            // Only the *new* compression during dt can then change the velocity.
            for(int pass=0;pass<sweeps;++pass) {
                double maximum=0;
                for(const auto &c:contacts) {
                    int i=c.a,j=c.b; V delta=old[j]-old[i];
                    double distance=std::sqrt(delta.dot(delta)+1e-24);
                    double overlap=c.reach-distance;
                    if(overlap<.00005) continue;
                    maximum=std::max(maximum,overlap);
                    V correction=delta*(overlap/(distance*(w[i]+w[j])));
                    V left=correction*(-w[i]),right=correction*w[j];
                    old[i]+=left;x[i]+=left;old[j]+=right;x[j]+=right;
                }
                for(int i=0;i<n;++i) if(w[i]) {
                    V before=old[i];
                    bed_contact(old[i],before,slope_normal,(old[i].z+slope*(old[i].x-toe))*nz-radius[i],0);
                    bed_contact(old[i],before,flat_normal,old[i].z-radius[i],0);
                    x[i]+=old[i]-before;
                }
                if(maximum<.0001) break;
            }
        }
        for(auto &b:bonds) {b.lambda=0;b.peak=0;}
        for(int sweep=0;sweep<sweeps;++sweep) {
            for(size_t k=0;k<bonds.size();++k) {
                Bond &b=bonds[k]; if(!b.live) continue; int e=original[k];
                int i=b.a,j=b.b; V d=x[j]-x[i];double dist=std::sqrt(d.dot(d)+1e-24);
                double natural=b.length*(deform?1-plastic[e]:1);
                double stretch=dist-natural;
                if(!deform && stretch>b.strength*b.length) {b.live=false;continue;}
                b.peak=std::max(b.peak,stretch/natural);
                double stiffness_alpha=deform?alpha/(1-.85*damage[e]):alpha;
                double dl=(-stretch-stiffness_alpha*b.lambda)/(w[i]+w[j]+stiffness_alpha);
                b.lambda+=dl; V corr=d*(dl/dist);
                x[i]+=corr*(-w[i]);x[j]+=corr*w[j];
            }
            for(auto c:contacts) {
                int i=c.a,j=c.b;V d=x[j]-x[i];double q=d.dot(d);
                if(q>=c.reach*c.reach || q<1e-24) continue;
                double dist=std::sqrt(q),pen=c.reach-dist;V normal=d*(1/dist);
                V friction=tangential_correction((x[j]-old[j])-(x[i]-old[i]),normal,mu_pair*pen);
                V corr=(normal*pen+friction)*(1/(w[i]+w[j]));
                x[i]+=corr*(-w[i]);x[j]+=corr*w[j];
            }
            for(int i=0;i<n;++i) if(w[i]) {
                bed_contact(x[i],old[i],slope_normal,(x[i].z+slope*(x[i].x-toe))*nz-radius[i],mu_slope);
                bed_contact(x[i],old[i],flat_normal,x[i].z-radius[i],mu_flat);
            }
        }
        if(!deform) {
            for(int i=0;i<n;++i) v[i]=(x[i]-old[i])*(1/dt);
            continue;
        }
        // Transport momentum through the whole constrained network, including reaction
        // forces from supports. Remove separating velocity produced by depenetration
        // at a previously closing contact; a physical opening contact remains free.
        for(int i=0;i<n;++i) {
            V incoming=v[i]; v[i]=(x[i]-old[i])*(1/dt);
            if(!w[i]) continue;
            auto cancel_separation=[&](V normal,double gap) {
                double out=v[i].dot(normal);
                if(gap<.00015 && incoming.dot(normal)<=0 && out>0) v[i]+=normal*(-out);
            };
            cancel_separation(slope_normal,(x[i].z+slope*(x[i].x-toe))*nz-radius[i]);
            cancel_separation(flat_normal,x[i].z-radius[i]);
        }
        for(const auto &c:contacts) if(c.closing) {
            V delta=x[c.b]-x[c.a];double dist=std::sqrt(delta.dot(delta)+1e-24);
            if(dist>c.reach+.00015) continue;
            V normal=delta*(1/dist);
            double speed=(v[c.b]-v[c.a]).dot(normal);
            if(speed<=0) continue;
            V impulse=normal*(-speed/(w[c.a]+w[c.b]));
            v[c.a]+=impulse*(-w[c.a]);v[c.b]+=impulse*w[c.b];
        }
        for(size_t k=0;k<bonds.size();++k) {
            Bond &b=bonds[k]; if(!b.live) continue;
            int e=original[k],i=b.a,j=b.b; V delta=x[j]-x[i];
            double dist=std::sqrt(delta.dot(delta)+1e-24), natural=b.length*(1-plastic[e]);
            // XPBD multiplier is compressive-positive. Return the rest length towards
            // the compression cap, with rate dependence and strain hardening.
            double compression=std::max(0.,alpha*b.lambda/natural);
            double yield=material[0]+material[1]*plastic[e];
            double before_compaction=plastic[e];
            plastic[e]=std::min(material[2],plastic[e]+(1-plastic[e])*std::max(0.,compression-yield)*(-std::expm1(-dt/material[3])));
            double failure=dt/material[4]*std::max(0.,b.peak/b.strength-1);
            if(crushing) {
                // Plastic work, normalized by link modulus. Accumulate only when
                // the natural link length actually shortens under compressive load.
                failure+=compression*(plastic[e]-before_compaction)/(material[6]*b.strength);
            }
            damage[e]=std::min(1.,damage[e]+failure);
            if(damage[e]>=1){b.live=false;continue;}
            if(w[i]+w[j]>0) {
                V normal=delta*(1/dist);
                V impulse=normal*(-material[5]*(v[j]-v[i]).dot(normal)/(w[i]+w[j]));
                v[j]+=impulse*w[j];v[i]+=impulse*(-w[i]);
            }
        }
        for(int sweep=0;sweep<sweeps;++sweep) {
            for(const auto &c:contacts) {
                int i=c.a,j=c.b;V delta=x[j]-x[i];double dist=std::sqrt(delta.dot(delta)+1e-24);
                if(dist>c.reach+0.00015) continue;
                V impulse=arrest(v[j]-v[i],delta*(1/dist),mu_pair)*(1/(w[i]+w[j]));
                v[i]+=impulse*(-w[i]);v[j]+=impulse*w[j];
            }
            for(int i=0;i<n;++i) if(w[i]) {
                if((x[i].z+slope*(x[i].x-toe))*nz<=radius[i]+.00015)
                    v[i]+=arrest(v[i],slope_normal,mu_slope);
                if(x[i].z<=radius[i]+.00015) v[i]+=arrest(v[i],flat_normal,mu_flat);
            }
        }
    }
    for(size_t e=0;e<bonds.size();++e) alive[original[e]]=bonds[e].live;
    for(int i=0;i<n;++i) {
        positions[3*i]=x[i].x;positions[3*i+1]=x[i].y;positions[3*i+2]=x[i].z;
        velocities[3*i]=v[i].x;velocities[3*i+1]=v[i].y;velocities[3*i+2]=v[i].z;
    }
    return 0;
}

extern "C" int fragment_step(int n,double* positions,double* velocities,const double* inverse,
    const double* radius,const double* pinned_until,int nb,const int* edges,const double* lengths,
    const double* strains,unsigned char* alive,double time,double dt,int steps,int sweeps,
    double compliance,double gravity,double slope,double toe,double mu_slope,double mu_flat,double mu_pair) {
    return advance(n,positions,velocities,inverse,radius,pinned_until,nb,edges,lengths,strains,alive,time,dt,steps,sweeps,compliance,gravity,slope,toe,mu_slope,mu_flat,mu_pair,nullptr,nullptr,nullptr);
}

extern "C" int deformable_step(int n,double* positions,double* velocities,const double* inverse,
    const double* radius,const double* pinned_until,int nb,const int* edges,const double* lengths,
    const double* strains,unsigned char* alive,double time,double dt,int steps,int sweeps,
    double compliance,double gravity,double slope,double toe,double mu_slope,double mu_flat,double mu_pair, double* plastic, double* damage, const double* material) {
    return advance(n,positions,velocities,inverse,radius,pinned_until,nb,edges,lengths,strains,alive,time,dt,steps,sweeps,compliance,gravity,slope,toe,mu_slope,mu_flat,mu_pair,plastic,damage,material);
}

extern "C" int crushing_step(int n,double* positions,double* velocities,const double* inverse,
    const double* radius,const double* pinned_until,int nb,const int* edges,const double* lengths,
    const double* strains,unsigned char* alive,double time,double dt,int steps,int sweeps,
    double compliance,double gravity,double slope,double toe,double mu_slope,double mu_flat,double mu_pair, double* plastic, double* damage, const double* material) {
    return advance(n,positions,velocities,inverse,radius,pinned_until,nb,edges,lengths,strains,alive,time,dt,steps,sweeps,compliance,gravity,slope,toe,mu_slope,mu_flat,mu_pair,plastic,damage,material,true);
}
