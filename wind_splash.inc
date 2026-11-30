// Parcel demands contain one physically distinct group of bed grains. Their material is
// debited from the exposed source before the new trajectories enter the air budget.
struct Lift {
    double x,y,z,vx,vy,vz,diameter,loading,mass,remaining,parent,bin,multiplicity;
};
struct Splash {
    const double *table;
    std::vector<Lift> demands;
    double *hist;
    bool secondary;
    double energy_share, elevation, ejection_scale;
    void scatter(std::uint64_t key, Vec pos, Vec &v, Vec normal, Vec tangent,
                 double vn, double vt, double diameter, double loading, double mass,
                 double left, long long id, bool &returned) {
        constexpr double degrees=57.29577951308232;
        double speed=norm(v);
        double angle=degrees*std::atan2(std::max(0.,-vn),vt);
        int angle_bin=angle<10 ? 0 : angle<20 ? 1 : angle<35 ? 2 : angle<60 ? 3 : 4;
        int speed_bin=speed<.5 ? 0 : speed<1 ? 1 : speed<2 ? 2 : speed<3 ? 3 : 4;
        int bin=speed_bin*5+angle_bin;
        double *row=hist+bin*12;
        // Aerodynamic loading affects drag only; d here is the equivalent ice diameter.
        double grain_mass=917.*3.141592653589793/6*diameter*diameter*diameter;
        double number=mass/grain_mass;
        row[0]+=1; row[1]+=mass; row[2]+=number;
        int ia=std::clamp(int(std::round(angle)),0,90), iv=std::clamp(int(std::round(speed*20)),0,100);
        const double *lookup=table+(ia*101+iv)*129*2;
        returned=vn<0 && uniform(key)<lookup[0];
        Vec forward = vt>1.e-10 ? (1./vt)*tangent : Vec{1,0,0};
        if (vt<=1.e-10) {
            forward=forward-dot(forward,normal)*normal;
            forward=(1./norm(forward))*forward;
        }
        double incoming2=speed*speed;
        double outgoing2=0;
        if (returned) {
            int k=1+int(128*uniform(key^0x3a51d87956ca45d1ULL));
            v=speed*(lookup[k*2]*forward+lookup[k*2+1]*normal);
            outgoing2=dot(v,v);
            row[3]+=1;row[4]+=mass;row[5]+=number;
        }
        if (!secondary || vn>=0) return;
        // Eq. 17 is a survival function for the number of observable *additional* grains.
        double available=std::max(0.,incoming2-outgoing2);
        double dev=-std::log1p(-uniform(key^0xec9c49aaa4143e19ULL));
        double ratio=available/(ejection_scale*ejection_scale);
        if (ratio<=dev || dev<=0.) return;
        int count=1+int(std::floor(std::log(ratio/dev)/2.7));
        row[6]+=number;row[7]+=number*count;
        double upward=elevation*0.017453292519943295;
        double takeoff=std::sqrt(energy_share*available/count);
        Vec child=takeoff*(std::cos(upward)*forward+std::sin(upward)*normal);
        demands.push_back({pos.x,pos.y,pos.z,child.x,child.y,child.z,diameter,loading,
                           mass*count,left,double(id),double(bin),double(count)});
        row[8]+=mass*count;
    }
};
extern "C" void *snow_splash_create(const double *table,double *hist,int secondary,double share,double elevation,double scale) {
    return new Splash{table,{},hist,bool(secondary),share,elevation,scale};
}
extern "C" void snow_splash_destroy(void *ctx) {delete static_cast<Splash*>(ctx);}
extern "C" size_t snow_splash_count(Splash *ctx) {return ctx->demands.size();}
extern "C" void snow_splash_copy(Splash *ctx,double *output) {
    static_assert(sizeof(Lift)==13*sizeof(double));
    std::memcpy(output,ctx->demands.data(),ctx->demands.size()*sizeof(Lift));ctx->demands.clear();
}

// Up to one outgoing parcel per material tag and request, merging cover/native of that tag.
extern "C" int snow_splash_withdraw(int count,const double *req,int nx,int ny,int layers,
        const double *geom,double *original,double *cover,double *first,double *surface,
        double *hist,double *gross,double *picked,double *children,double *time_left,long long *parent,double *inlet_share) {
    int used=0; const int cells=nx*ny;
    for (int k=0;k<count;++k) {
        const double *r=req+13*k;
        int i=std::clamp(int(std::floor((r[0]-geom[0])/geom[2])),0,nx-1);
        int j=std::clamp(int(std::floor((r[1]-geom[1])/geom[2])),0,ny-1);
        int col=i*ny+j,top=-1; double loose=0;
        for (int l=0;l<layers;l++) {
            loose+=cover[l*cells+col];
            if (top<0 && original[l*cells+col]>0) top=l;
        }
        double covered=std::min(loose,r[8]);
        double native=top<0 ? 0. : std::min(original[top*cells+col],r[8]-covered);
        double total=covered+native;
        if (total<=0) continue;
        double when=geom[4]-r[9];
        if (native>0) {
            int idx=top*cells+col;
            original[idx]-=native;
            if (!std::isfinite(first[idx]) || when<first[idx]) first[idx]=when;
        }
        const int group_start=used;
        for (int l=0;l<layers;l++) {
            double &store=cover[l*cells+col];
            double share=loose<=r[8] ? store : store*(covered/loose);
            store-=share; if (l==top) share+=native;
            if (share<=0) continue;
            gross[l]+=share;
            // The feeder is the last material tag. A mixed bed sample has one
            // trajectory, including the exact incoming-origin part of its mass.
            if (inlet_share && l==layers-1 && used>group_start) {
                children[13*(used-1)+11]+=share;
                inlet_share[used-1]=share;
                continue;
            }
            if (inlet_share) inlet_share[used]=(l==layers-1 ? share : 0.);
            double *g=children+13*used;
            for (int j=0;j<6;j++) g[j]=r[j];
            g[2]+=.5*r[6];g[6]=g[7]=g[8]=0.;g[9]=r[6];g[10]=r[7];g[11]=share;g[12]=l;
            time_left[used]=std::max(0.,r[9]);parent[used]=static_cast<long long>(r[10]);++used;
        }
        surface[col]-=total/geom[3];picked[i]+=total;
        double *row=hist+12*int(r[11]);double grain_mass=917.*3.141592653589793/6*std::pow(r[6],3);
        row[9]+=total;row[10]+=total/grain_mass;row[11]+=total/(r[12]*grain_mass);
    }
    return used;
}
