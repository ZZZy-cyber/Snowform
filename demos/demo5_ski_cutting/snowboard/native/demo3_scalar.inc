struct V { double x,y,z; };
FN V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
FN V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
FN V operator*(V a,double k){return {a.x*k,a.y*k,a.z*k};}
FN void operator+=(V& a,V b){a=a+b;}
FN void operator-=(V& a,V b){a=a-b;}
FN double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
FN V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
FN double mag(V a){return sqrt(dot(a,a));}
FN bool planeContact(V lo,V hi,int plane,V p,double radius,V& normal,double& distance){
 if(plane==1){normal={0,0,1};distance=p.z;return distance<radius;}

 if(p.x<lo.x-radius || p.x>hi.x+radius || p.y<lo.y-radius || p.y>hi.y+radius || p.z<lo.z-radius || p.z>hi.z+radius)return false;
 if(p.x<=lo.x && p.y>=lo.y && p.y<=hi.y && p.z>=lo.z && p.z<=hi.z){normal={-1,0,0};distance=lo.x-p.x;return distance<radius;}
 V d=p-V{clip(p.x,lo.x,hi.x),clip(p.y,lo.y,hi.y),clip(p.z,lo.z,hi.z)};
 double ds=dot(d,d);
 if(ds>0){distance=sqrt(ds);normal=d*(1./distance);return distance<radius;}
 const double face[]={p.x-lo.x,hi.x-p.x,p.y-lo.y,hi.y-p.y,p.z-lo.z,hi.z-p.z};
 const V normals[]={{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
 int id=0;for(int k=1;k<6;k++)if(face[k]<face[id])id=k;distance=-face[id];normal=normals[id];return true;
}
struct B {int a,b;double L,k,A,ft,gc,plastic=0,damage=0;V tang{},normal{};};
// Finite, pressure-formed snow/concrete patch. Input dimensions are SI.
struct Patch { bool active=false, spent=false; double area=0,damage=0; V slip{}, tilt{}, normal{}; };
struct Interface {
    double peakPa=1800, onset=.00010, release=.00085, preloadPa=8000;
    double work=0, dissipation=0, storage=0;
    int captures[2]{}, releases[2]{};
    FN void apply(Patch &p, int body, V n, double gap, double fn, double r, double m,
               V v,V w,double dt,V& force,V& torque) {
        if (gap>=release) {p=Patch{}; return;}
        if (!p.active && !p.spent && fn>0) {
            p.active=true;p.normal=n;
            ++captures[body];
        }
        if (!p.active) return;
        const double projected=3.141592653589793*r*r;
        // Subsequent compression brings fresh concrete asperities into contact even while
        // the old patch is sliding. Newly recruited area starts with zero shear or twist.
        // Area-weighted displacement conserves the old elastic resultant; mixing loss is explicit.
        double loaded=projected*minimum(1.,fn/(projected*preloadPa));
        if (gap<=0 && loaded>p.area) {
            double fraction=p.area/loaded;
            double oldEnergy=.5*p.area*(peakPa/onset)*(1-p.damage)*
                             (dot(p.slip,p.slip)+dot(p.tilt,p.tilt));
            dissipation+=oldEnergy*(1-fraction);
            p.slip=p.slip*fraction;
            p.tilt=p.tilt*fraction;
            p.area=loaded;
        }
        V lever=n*(-r),u=v+cross(w,lever);
        p.slip-=n*dot(p.slip,n);p.slip+=(u-n*dot(u,n))*dt;
        const double arm=.65*r;
        p.tilt+=w*(arm*dt);
        double opening=maximum(0.,gap);
        double separation=sqrt(opening*opening+dot(p.slip,p.slip)+dot(p.tilt,p.tilt));
        double k=p.area*peakPa/onset;
        double damage=separation>onset ? minimum(1.,release*(1-onset/separation)/(release-onset)) : 0.;
        double prev=p.damage;
        p.damage=maximum(prev,damage);
        dissipation+=.5*k*(p.damage-prev)*separation*separation;
        if (p.damage>=1) {p.spent=true;p.active=false;++releases[body];return;}
        double live=1-p.damage;
        // Mixed-mode elastic contact, viscous shear and rotational damping use the same patch strength.
        double c=.55*2*sqrt(k*m)*live;
        V tang=u-n*dot(u,n),openingRate=gap>0 ? n*dot(n,u) : V{};
        V f=(p.slip+n*opening)*(-k*live)-(tang+openingRate)*c;
        V moment=cross(lever,f)-p.tilt*(arm*k*live)-w*(c*arm*arm);
        force+=f;torque+=moment;work+=dt*(dot(f,v)+dot(moment,w));
        dissipation+=dt*c*(dot(tang,tang)+dot(openingRate,openingRate)+arm*arm*dot(w,w));
        storage+=.5*k*live*separation*separation;
    }
};

FN V rollImpulse(V relative,V normal,double fn,double radius,double inertia,double dt){
        double spin=dot(relative,normal);
        V wr=relative-normal*spin;
        double wrn=mag(wr);
        return wr*(minimum(inertia,.18*fn*radius*dt/maximum(1.e-14,wrn)))+
            normal*(copysign(minimum(inertia*std::abs(spin),.07*fn*radius*dt),spin));
    }
