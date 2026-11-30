// Finite, pressure-formed snow/concrete patch. Input dimensions are SI.
struct Patch { bool active=false, spent=false; double area=0,damage=0; V slip{}, tilt{}, normal{}; };
struct Interface {
    double peakPa=1800, onset=.00010, release=.00085, preloadPa=8000;
    double work=0, dissipation=0, storage=0;
    int captures[2]{}, releases[2]{};
    void apply(Patch &p, int body, V n, double gap, double fn, double r, double m,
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
        double loaded=projected*std::min(1.,fn/(projected*preloadPa));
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
        double opening=std::max(0.,gap);
        double separation=sqrt(opening*opening+dot(p.slip,p.slip)+dot(p.tilt,p.tilt));
        double k=p.area*peakPa/onset;
        double damage=separation>onset ? std::min(1.,release*(1-onset/separation)/(release-onset)) : 0.;
        double prev=p.damage;
        p.damage=std::max(prev,damage);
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

