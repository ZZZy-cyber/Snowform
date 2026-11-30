// Flight and surface events for drifting snow. Positions in m, velocities in m/s.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <cstring>

namespace {
struct Vec { double x,y,z; };
Vec operator+(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec operator*(double k, Vec a) { return {k*a.x,k*a.y,k*a.z}; }
double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
double norm(Vec a) { return std::sqrt(dot(a,a)); }

struct Domain {
    const double *height, *wind;
    int nx,ny;
    double dx,xmin,ymin,xmax,ymax,roof,rough,speed,ustar;
    bool mirror,advection_transect;
    double circulation,wall_scale,duct_height;
    double fold(double y, bool &flipped) const {
        if (!mirror || (y>=ymin && y<ymax)) { flipped=false; return y; }
        const double width=ymax-ymin;
        double a=std::fmod(y-ymin,2*width);
        if (a<0) a+=2*width;
        flipped=a>=width;
        return ymin+(flipped ? 2*width-a : a);
    }
    double sample(const double *field,Vec p) const {
        bool reflected;
        double x=std::clamp((p.x-xmin)/dx-.5,0.,double(nx-1));
        double y=std::clamp((fold(p.y,reflected)-ymin)/dx-.5,0.,double(ny-1));
        int i=int(x),j=int(y),k=std::min(i+1,nx-1),l=std::min(j+1,ny-1);
        double a=x-i,b=y-j;
        return (1-a)*((1-b)*field[i*ny+j]+b*field[i*ny+l])+a*((1-b)*field[k*ny+j]+b*field[k*ny+l]);
    }
    double field(int k,Vec p) const { return sample(wind+k*nx*ny,p); }
    double gap(Vec p) const { return p.z-sample(height,p); }
    Vec flow(Vec p) const {
        double z=std::max(gap(p),0.);
        double u=ustar*field(0,p)/.4*std::log1p(std::max(z,.0002)/rough);
        if (advection_transect) u*=field(4,p);
        u=std::min(1.55*speed,u);
        double w=u*field(1,p);
        double vertical=0.;
        if (circulation!=0 && z<duct_height) {
            // Derivatives of a stream function: no through-flow at the bed, walls
            // or duct ceiling. The bottom pair returns air toward the centre.
            const double width=ymax-ymin, scale=.15*width, k=6.283185307179586/width;
            bool reflected;
            const double phase=k*(fold(p.y,reflected)-.5*(ymin+ymax));
            const double a=-std::expm1(-z/wall_scale),g=z-wall_scale*a;
            const double e=std::exp(-z/scale),b=1.-z/duct_height,A=speed*circulation;
            const double lateral=-A*std::sin(phase)*e*((a-g/scale)*b*b-2*g*b/duct_height);
            w+=reflected ? -lateral : lateral;
            vertical=A*k*std::cos(phase)*g*e*b*b;
        }
        return {u,w,(u*field(2,p)+w*field(3,p))*std::exp(-z/.075)+vertical};
    }
};
struct Arc {
    Vec pos, vel, target;
    double tau,duration;
    bool integrated;
    Vec velocity(double t) const {
        return vel+(-std::expm1(-t/tau))*(target-vel);
    }
    Vec position(double t) const {
        if (!integrated) return pos+t*velocity(duration);
        // Integral of dv/dt=(target-v)/tau with the frozen midpoint coefficients.
        return pos+t*vel+(t+tau*std::expm1(-t/tau))*(target-vel);
    }
};
Arc arc(const Domain &d,Vec pos, Vec vel,Vec slip,double diameter,double density,double dt,bool midpoint) {
    auto dynamics=[&](Vec air,Vec probe) {
        double re=1.2*diameter*norm(air-probe)/1.8e-5;
        double tau=density*diameter*diameter/(18*1.8e-5*(1+.15*std::pow(re,.687)));
        air.z-=9.81*tau;
        return Arc{pos,vel,air,tau,dt,midpoint};
    };
    Arc initial=dynamics(d.flow(pos)+slip,vel);
    if (!midpoint) return initial;
    double half=.5*dt;
    return dynamics(d.flow(initial.position(half))+slip,initial.velocity(half));
}
// Crossing tolerance is a fraction of the actual step; there is no fixed flight microstep.
template<class Inside> double crossing(double lo,double hi,Inside inside) {
    for (int iteration=0;iteration<14;++iteration) {
        double mid=.5*(lo+hi);
        if (inside(mid)) lo=mid; else hi=mid;
    }
    return hi;
}
double uniform(std::uint64_t key) {
    key += 0x9e3779b97f4a7c15ULL;
    key=(key^(key>>30))*0xbf58476d1ce4e5b9ULL;
    key=(key^(key>>27))*0x94d049bb133111ebULL;
    return double((key^(key>>31))>>11)*0x1.0p-53;
}
}
#include "wind_splash.inc"
// status: flying=0, settled=1, downstream=2, side/upstream=3, ceiling=4
extern "C" int wind_contacts(int n, double *grains, const long long *ids, int *hit_count,
        const double *normal_draw, const double *height,const double *fields,int nx,int ny,
        const double *settings,int mode,int mirror,long long seed,int *status,
        double *exit_height,double *returned_x,double *stats,Splash *splash,const double *partial_dt,
        double *sensor_mass_y) {
    double dx=settings[0],dt=settings[8];
    Domain d{height,fields,nx,ny,dx,settings[1],settings[2],settings[1]+nx*dx,settings[2]+ny*dx,
             settings[3],settings[4],settings[5],settings[6],bool(mirror),bool(settings[13]),settings[14],settings[15],settings[16]};
    const bool event=(mode==1 || mode==2), midpoint=(mode==2 || mode==3);
    for (int i=0;i<n;++i) {
        double *g=grains+i*13;
        Vec pos{g[0],g[1],g[2]},vel{g[3],g[4],g[5]},slip{g[6],g[7],g[8]};
        const double step=partial_dt ? partial_dt[i] : dt;
        const double mass=g[11],decay=std::exp(-step/.055);
        double noise=d.ustar*d.field(0,pos)*std::sqrt(1-decay*decay);
        const double *draw=normal_draw+3*i;
        Vec next=decay*slip+noise*Vec{1.4*draw[0],.8*draw[1],.7*draw[2]};
        Vec forcing=midpoint ? .5*(slip+next) : next;
        double remaining=step;
        int encounters=0;
        while (remaining>1.e-12) {
            Arc path=arc(d,pos,vel,forcing,g[9],g[10],remaining,midpoint);
            double duration=remaining;
            Vec end=path.position(duration);
            int boundary=0;
            auto limit=[&](bool crossed,int code,auto inside){
                if (!crossed) return;
                double t=crossing(0.,duration,[&](double t){return inside(path.position(t));});
                if (!boundary || t<duration) {duration=t;boundary=code;}
            };
            limit(end.x>=d.xmax,2,[&](Vec p){return p.x<d.xmax;});
            limit(end.x<d.xmin,3,[&](Vec p){return p.x>=d.xmin;});
            if (!mirror) {
                limit(end.y<d.ymin,3,[&](Vec p){return p.y>=d.ymin;});
                limit(end.y>=d.ymax,3,[&](Vec p){return p.y<d.ymax;});
            }
            limit(end.z>=d.roof,4,[&](Vec p){return p.z<d.roof;});
            if (boundary) end=path.position(duration);
            double g0=d.gap(pos),g1=d.gap(end),hi=duration;
            bool hit=g1<=0;
            if (event && !hit && (std::abs(end.x-pos.x)+std::abs(end.y-pos.y)>.5*dx)) {
                hi=.5*duration;
                hit=d.gap(path.position(hi))<=0;
            }
            auto record_crossing=[&](double until) {
                if (!sensor_mass_y) return;
                // A frozen drag arc can reverse horizontal direction at most once.
                // Inspect its downwind-moving interval for an optical crossing.
                double first=0., last=until;
                if (path.integrated && path.vel.x*path.velocity(until).x<0.) {
                    const double turn=path.tau*std::log((path.target.x-path.vel.x)/path.target.x);
                    if(path.vel.x<0.)first=turn; else last=turn;
                }
                const double plane=settings[17];
                if(path.position(first).x>=plane || path.position(last).x<plane)return;
                double t=crossing(first,last,[&](double time){return path.position(time).x<plane;});
                Vec at=path.position(t);
                double z=d.gap(at);
                if(z>=.01 && z<.15) {
                    bool reflected;
                    int j=std::clamp(int(std::floor((d.fold(at.y,reflected)-d.ymin)/dx)),0,ny-1);
                    sensor_mass_y[j]+=mass;
                }
            };
            if (boundary && (!hit || !event)) {
                record_crossing(duration);
                pos=end;vel=path.velocity(duration);status[i]=boundary;exit_height[i]=d.gap(pos);break;
            }
            vel=path.velocity(remaining);
            if (!hit) {record_crossing(duration);pos=end;break;}
            double hit_time=remaining;
            if (event) {
                hit_time=crossing(0.,hi,[&](double t){return d.gap(path.position(t))>0;});
                pos=path.position(hit_time);vel=path.velocity(hit_time);
            } else pos=end;
            record_crossing(hit_time);
            bool reflected;
            pos.y=d.fold(pos.y,reflected);
            if (reflected) {vel.y=-vel.y;next.y=-next.y;forcing.y=-forcing.y;}
            double depth=std::max(-g1,0.);
            stats[0]+=1; stats[1]+=mass;
            // Delay that this event recovers, or estimated delay in the endpoint scheme.
            double delay=event ? remaining-hit_time : remaining*depth/std::max(std::max(g0,0.)+depth,1.e-15);
            stats[4]+=mass*delay; stats[5]+=mass*depth;
            Vec normal{-d.field(2,pos),-d.field(3,pos),1.};
            normal=(1./norm(normal))*normal;
            double vn=dot(vel,normal);
            Vec tangent=vel-vn*normal;
            double vt=norm(tangent);
            double prob=settings[7]*(-std::expm1(-vt/settings[9]));
            std::uint64_t key=std::uint64_t(seed)+std::uint64_t(ids[i])*0x9e3779b97f4a7c15ULL
                +std::uint64_t(hit_count[i]++)*0xd2b74407b1ce6e93ULL;
            bool returned=false;
            if (splash && d.sample(height,pos)>0) {
                splash->scatter(key,pos,vel,normal,tangent,vn,vt,g[9],g[10],mass,remaining-hit_time,ids[i],returned);
            } else if (!splash && d.speed>0 && vn<0 && vt>1.e-6 && uniform(key)<prob) {
                returned=true;
                double angle=(settings[11]+(settings[12]-settings[11])*uniform(key^0x632be59bd9b4e019ULL))*0.017453292519943295;
                vel=(settings[10]*norm(vel))*((std::cos(angle)/vt)*tangent+std::sin(angle)*normal);
            }
            if (!returned) {
                status[i]=1;pos.z=d.sample(height,pos);break;
            }
            stats[2]+=1;stats[3]+=mass;
            int cell=std::clamp(int(std::floor((pos.x-d.xmin)/dx)),0,nx-1);
            returned_x[cell]+=mass;
            pos.z=d.sample(height,pos)+.5*g[9];
            if (!event) break;
            remaining-=hit_time;
            if (++encounters>64) return -1;
        }
        bool flipped;
        pos.y=d.fold(pos.y,flipped);
        if (flipped) {vel.y=-vel.y;next.y=-next.y;}
        g[0]=pos.x;g[1]=pos.y;g[2]=pos.z;g[3]=vel.x;g[4]=vel.y;g[5]=vel.z;
        g[6]=next.x;g[7]=next.y;g[8]=next.z;
    }
    return 0;
}
