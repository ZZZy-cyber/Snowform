// Cohesive discrete ice grains. SI; all intergranular impulses are equal and opposite.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Vec {
    double x=0,y=0,z=0;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double s) const {return {x*s,y*s,z*s};}
    Vec& operator+=(Vec b) {*this=*this+b;return *this;}
    Vec& operator-=(Vec b) {*this=*this-b;return *this;}
};
double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
double norm(Vec a){return std::sqrt(dot(a,a));}
Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec limited(Vec a,double cap){double n=norm(a);return n>cap ? a*(cap/n) : a;}
struct Grain {Vec x,v,w; double r,m,im,ii,loading;int bonds=0;};
struct Neck {int a,b;double rest,initial,area,broken=-1;Vec shear;};
struct Contact {int a,b;Vec n;double gap,incident,target,adhesion,normal=0;Vec tangent; int joint=-1;};
struct Pair {int a,b;};
uint64_t pair_key(int a,int b){return (uint64_t(std::min(a,b))<<32)|uint32_t(std::max(a,b));}
struct Joint {int a,b;double born,broken,incident,remaining,impulse,sliding;};
struct Model {
    std::vector<Grain> g;
    std::vector<Neck> edges;
    std::vector<Pair> neighbors;
    std::vector<Vec> last;
    std::vector<Contact> contacts;
    std::vector<int> floor_id;
    std::vector<Pair> near_contacts;
    double E,G,tensile,shear,cap,damping,mu,mu_floor,rolling,floor_pressure,gravity,skin,cell;
    Vec floor_impulse,air_impulse;
    double pair_pressure,release_fraction,activation_speed;
    std::unordered_set<uint64_t> original;
    // A value of -1 inhibits immediate re-capture after shear failure until the surfaces separate.
    std::unordered_map<uint64_t,int> current;
    std::vector<Joint> history;
    double pull_force(double r) const {return pair_pressure*3.141592653589793*r*r;}
    void sever(int index,double when){
        auto &j=history[index];j.broken=when;current[pair_key(j.a,j.b)]=-1;
    }
    double peak_overlap=0,time=0;
    int iters;

    void rebuild(){
        Vec lo=g[0].x,hi=lo;
        for(auto &p:g){
            lo={std::min(lo.x,p.x.x),std::min(lo.y,p.x.y),std::min(lo.z,p.x.z)};
            hi={std::max(hi.x,p.x.x),std::max(hi.y,p.x.y),std::max(hi.z,p.x.z)};
        }
        int nx=int((hi.x-lo.x)/cell)+3,ny=int((hi.y-lo.y)/cell)+3,nz=int((hi.z-lo.z)/cell)+3;
        std::vector<int> head(nx*ny*nz,-1),next(g.size());
        neighbors.clear();last.resize(g.size());
        for(int i=0;i<int(g.size());++i){
            auto &p=g[i];last[i]=p.x;
            int x=1+int((p.x.x-lo.x)/cell),y=1+int((p.x.y-lo.y)/cell),z=1+int((p.x.z-lo.z)/cell);
            for(int ix=x-1;ix<=x+1;++ix)for(int iy=y-1;iy<=y+1;++iy)for(int iz=z-1;iz<=z+1;++iz){
                for(int j=head[(ix*ny+iy)*nz+iz];j>=0;j=next[j]){
                    Vec d=p.x-g[j].x;double span=p.r+g[j].r+skin;
                    if(dot(d,d)<=span*span)neighbors.push_back({i,j});
                }
            }
            int c=(x*ny+y)*nz+z;next[i]=head[c];head[c]=i;
        }
    }
    Vec slip(int a,int b,Vec n) const {
        auto &p=g[a];Vec vel=p.v-cross(p.w,n)*p.r;
        if(b>=0){auto &q=g[b];vel-=q.v+cross(q.w,n)*q.r;}
        return vel;
    }
    void impulse(int a,int b,Vec n,Vec J){
        auto &p=g[a];p.v+=J*p.im;p.w-=cross(n,J)*(p.ii*p.r);
        if(b>=0){auto &q=g[b];q.v-=J*q.im;q.w-=cross(n,J)*(q.ii*q.r);}
    }
    void bonds(double dt){
        for(auto &e:edges){
            if(e.broken>=0)continue;
            auto &a=g[e.a],&b=g[e.b];
            Vec d=a.x-b.x;double length=norm(d);Vec n=d*(1./length);
            double arm_a=length*a.r/(a.r+b.r),arm_b=length-arm_a;
            Vec v=a.v-b.v-cross(a.w,n)*arm_a-cross(b.w,n)*arm_b;
            double vn=dot(v,n);Vec vt=v-n*vn;
            e.shear=e.shear-n*dot(e.shear,n)+vt*dt;
            double strain=(length-e.rest)/e.initial;
            if(strain < -cap/E){
                e.rest=length+e.initial*cap/E;
                strain=-cap/E;
            }
            double stress=E*strain;
            Vec tau=e.shear*(G/e.initial);
            if(std::pow(std::max(0.,stress)/tensile,2)+dot(tau,tau)/(shear*shear)>1.){
                e.broken=time;--a.bonds;--b.bonds;
                if(pair_pressure>0)original.erase(pair_key(e.a,e.b));
                continue;
            }
            double meff=1./(a.im+b.im),k=E*e.area/e.initial;
            double visc=2*damping*std::sqrt(k*meff);
            Vec J=(n*(-stress*e.area-vn*visc)-tau*e.area-vt*(.4*visc))*dt;
            a.v+=J*a.im;b.v-=J*b.im;
            a.w-=cross(n,J)*(arm_a*a.ii);b.w-=cross(n,J)*(arm_b*b.ii);
        }
    }
    void add_contact(int a,int b,Vec n,double gap,double dt){
        double vn=dot(slip(a,b,n),n);
        // Predict one step ahead. The first impulse may lie within dt of physical contact.
        int joint=-1;
        if(b>=0 && pair_pressure>0.){
            const auto key=pair_key(a,b);
            auto it=current.find(key);
            if(it!=current.end()){
                double release=release_fraction*std::min(g[a].r,g[b].r);
                if(gap>release){
                    if(it->second>=0)history[it->second].broken=time;
                    current.erase(it);
                } else joint=it->second;
            }
        }
        if(joint<0 && gap>1e-11 && gap+vn*dt>0)return;
        // A finite pull-off impulse is available only after physical plate contact.
        // A fast departing grain exceeds it and is free in the next step.
        double pull = b<0 && gap<=1e-11 ? floor_pressure*3.141592653589793*g[a].r*g[a].r*dt : 0.;
        if(joint>=0)pull=pull_force(std::min(g[a].r,g[b].r))*dt;
        contacts.push_back({a,b,n,gap,vn,-std::max(gap,0.)/dt,pull,0.,{},joint});
        peak_overlap=std::max(peak_overlap,-gap/(b<0 ? g[a].r : std::min(g[a].r,g[b].r)));
    }
    void resolve(Contact &c){
        auto &a=g[c.a];
        double inv=a.im+(c.b>=0 ? g[c.b].im:0.);
        Vec v=slip(c.a,c.b,c.n);
        double vn=dot(v,c.n);
        // A grain pressed into the plate has no downward mobility. Eliminate
        // its floor normal in this pair solve (the coupled two-contact block).
        // The plate gets the equal reaction through its own contact record.
        int support=-1;
        if(c.b>=0 && vn<c.target){
            int lower=c.n.z>0 ? c.b:c.a;
            if(floor_id[lower]>=0 && g[lower].x.z-g[lower].r<1e-10 && g[lower].v.z<=0.)
                support=lower;
        }
        double mobility=inv-(support>=0 ? g[support].im*c.n.z*c.n.z : 0.);
        double next=std::max(-c.adhesion,c.normal+(c.target-vn)/mobility);
        impulse(c.a,c.b,c.n,c.n*(next-c.normal));
        if(support>=0 && g[support].v.z<0.){
            contacts[floor_id[support]].normal-=g[support].v.z*g[support].m;
            g[support].v.z=0.;
        }
        Vec updated=slip(c.a,c.b,c.n);
        Vec vt=updated-c.n*dot(updated,c.n);
        Vec jt=limited(c.tangent-vt*(1./(3.5*inv)),(next+c.adhesion)*(c.b<0?mu_floor:mu));
        impulse(c.a,c.b,c.n,jt-c.tangent);
        c.normal=next;c.tangent=jt;
    }
    void update_joint(const Contact &c,double dt){
        const auto &a=g[c.a],&b=g[c.b];
        const double r=std::min(a.r,b.r);
        Vec relative=slip(c.a,c.b,c.n);
        double normal=dot(relative,c.n);
        Vec tangent=relative-c.n*normal;
        if(c.joint>=0){
            auto &joint=history[c.joint];
            // Count sliding at the Coulomb limit; rolling without slip does no shear work.
            if(norm(c.tangent) >= .999*mu*(c.normal+c.adhesion))
                joint.sliding+=norm(tangent)*dt;
            if(joint.sliding>2.*release_fraction*r)sever(c.joint,time+dt);
            return;
        }
        if(c.incident>=-activation_speed || c.normal<=0. || c.gap+normal*dt>1e-9)return;
        auto key=pair_key(c.a,c.b);
        if(original.count(key) || current.count(key))return;
        // Work needed to pull a fresh contact apart over its finite range.
        // Compare only residual separating and sliding energy after dissipative contact.
        double meff=1./(a.im+b.im);
        double residual=.5*meff*(std::pow(std::max(0.,normal),2)+dot(tangent,tangent)/3.5);
        if(residual>pull_force(r)*release_fraction*r)return;
        current.emplace(key,int(history.size()));
        history.push_back({c.a,c.b,time+dt,-1.,c.incident,normal,c.normal,0.});
    }
    void step(double dt){
        for(auto &p:g){
            p.v.z-=gravity*dt;
            if(!p.bonds){
                double d=2*p.r, re=1.2*d*norm(p.v)/1.8e-5;
                double tau=p.loading*d*d/(18*1.8e-5*(1+.15*std::pow(re,.687)));
                Vec dv=p.v*std::expm1(-dt/tau);
                p.v+=dv;air_impulse+=dv*p.m;
            }
        }
        bonds(dt);
        bool stale=last.empty();
        for(int i=0;!stale&&i<int(g.size());++i){
            Vec drift=g[i].x-last[i];
            stale=dot(drift,drift)>.20*skin*skin;
        }
        if(stale)rebuild();
        contacts.clear();near_contacts.clear();floor_id.assign(g.size(),-1);
        for(const auto &pair:neighbors){
            auto &a=g[pair.a],&b=g[pair.b];
            Vec delta=a.x-b.x;double length=norm(delta);
            if(length-a.r-b.r<.45*skin)near_contacts.push_back(pair);
            add_contact(pair.a,pair.b,delta*(1./std::max(length,1e-18)),length-a.r-b.r,dt);
        }
        for(int i=0;i<int(g.size());++i){
            int index=static_cast<int>(contacts.size());
            add_contact(i,-1,{0,0,1},g[i].x.z-g[i].r,dt);
            if(int(contacts.size())>index)floor_id[i]=index;
        }
        for(int k=0;k<iters;++k){
            if(k%2==0)for(auto &c:contacts)resolve(c);
            else for(auto i=contacts.rbegin();i!=contacts.rend();++i)resolve(*i);
        }
        for(auto &c:contacts){
            if(c.b>=0 && pair_pressure>0.)update_joint(c,dt);
            if(c.b<0){
                floor_impulse+=c.n*c.normal+c.tangent;
                auto &p=g[c.a];
                p.w-=limited({p.w.x,p.w.y,0.},rolling*(c.normal+c.adhesion)*p.r*p.ii);
            }
        }
        for(auto &p:g)p.x+=p.v*dt;
        // Split positional correction carries no restitution or horizontal momentum.
        for(int sweep=0;sweep<96;++sweep){
            for(auto &p:g)p.x.z=std::max(p.x.z,p.r);
            double worst=0.;
            for(size_t k=0;k<near_contacts.size();++k){
                auto &pair=near_contacts[sweep%2 ? near_contacts.size()-1-k : k];
                auto &a=g[pair.a],&b=g[pair.b];Vec delta=a.x-b.x;double dist=norm(delta);
                double pen=a.r+b.r-dist;
                if(pen<=1e-10 || dist<=0)continue;
                Vec n=delta*(1./dist),da=n,db=n;
                if(a.x.z<=a.r+1e-10 && n.z<0)da.z=0;
                if(b.x.z<=b.r+1e-10 && n.z>0)db.z=0;
                // Bound the geometric preconditioner for large grain-size ratios.
                // Physical impulses above always use the true inverse masses.
                double share_a=std::clamp(b.m/(a.m+b.m),.10,.90),share_b=1.-share_a;
                double mobility=share_a*dot(n,da)+share_b*dot(n,db);
                a.x+=da*(share_a*pen/mobility);b.x-=db*(share_b*pen/mobility);
                worst=std::max(worst,pen);
            }
            if(worst<1e-9)break;
        }
        for(auto &p:g)p.x.z=std::max(p.x.z,p.r);
        time+=dt;
    }
};

extern "C" Model* create_drop(int n,const double* x,const double* r,const double* m,
    const double* load,int ne,const int* edges,const double* opt,double speed){
    auto s=new Model;
    s->E=opt[0];s->G=opt[0]/(2*(1+opt[1]));s->tensile=opt[2];s->shear=opt[3];
    s->cap=opt[4];s->damping=opt[5];s->mu=opt[6];s->mu_floor=opt[7];
    s->rolling=opt[8];s->gravity=opt[9];s->iters=int(opt[10]);
    double max_radius=*std::max_element(r,r+n);
    s->floor_pressure=opt[12];s->pair_pressure=opt[13];s->release_fraction=opt[14];s->activation_speed=opt[15];
    s->skin=.4*max_radius;s->cell=2*max_radius+s->skin;
    for(int i=0;i<n;i++)s->g.push_back({{x[3*i],x[3*i+1],x[3*i+2]},{0,0,-speed},{},r[i],m[i],1/m[i],2.5/(m[i]*r[i]*r[i]),load[i],0});
    for(int i=0;i<ne;++i){
        int a=edges[2*i],b=edges[2*i+1];double length=norm(s->g[a].x-s->g[b].x);
        double neck=opt[11]*std::min(r[a],r[b]);
        s->edges.push_back({a,b,length,length,3.141592653589793*neck*neck,-1,{}});
        ++s->g[a].bonds;++s->g[b].bonds;
        if(s->pair_pressure>0.)s->original.insert(pair_key(a,b));
    }
    return s;
}
extern "C" void run_drop(Model* s,int steps,double dt){for(int i=0;i<steps;++i)s->step(dt);}
extern "C" int state_drop(Model* s,double* x,double* v,double* w,int* degree,double* metrics){
    for(int i=0;i<int(s->g.size());++i){
        const auto &p=s->g[i];
        x[3*i]=p.x.x;x[3*i+1]=p.x.y;x[3*i+2]=p.x.z;
        v[3*i]=p.v.x;v[3*i+1]=p.v.y;v[3*i+2]=p.v.z;
        w[3*i]=p.w.x;w[3*i+1]=p.w.y;w[3*i+2]=p.w.z;degree[i]=p.bonds;
    }
    Vec J=s->floor_impulse,D=s->air_impulse;
    metrics[0]=J.x;metrics[1]=J.y;metrics[2]=J.z;metrics[3]=D.x;metrics[4]=D.y;metrics[5]=D.z;metrics[6]=s->peak_overlap;
    return std::count_if(s->contacts.begin(),s->contacts.end(),[](auto &c){return c.normal!=0. || dot(c.tangent,c.tangent)>0.;});
}
extern "C" void copy_contacts(Model* s,int* pair,double* values){
    for(const auto &c:s->contacts)if(c.normal!=0. || dot(c.tangent,c.tangent)>0.){
        *pair++=c.a;*pair++=c.b;
        *values++=c.normal;*values++=norm(c.tangent);*values++=c.incident;
        *values++=dot(s->slip(c.a,c.b,c.n),c.n);
        *values++=c.n.x;*values++=c.n.y;*values++=c.n.z;
    }
}
extern "C" int count_joints(Model* s){return int(s->history.size());}
extern "C" void copy_joints(Model* s,int* pairs,double* data){
    for(const auto &j:s->history){
        *pairs++=j.a;*pairs++=j.b;*data++=j.born;*data++=j.broken;
        *data++=j.incident;*data++=j.remaining;*data++=j.impulse;
    }
}
extern "C" void finish_drop(Model* s,double* breaks){for(auto &e:s->edges)*breaks++=e.broken;delete s;}
