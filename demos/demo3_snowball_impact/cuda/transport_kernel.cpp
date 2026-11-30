// Continue the impact integrator, with still-air drag and rough-surface rolling resistance.
#include "impact_kernel.cpp"
struct Quaternion { double x=0,y=0,z=0,w=1; };
struct Tail {
    std::vector<double> firstFloor,volume,iceD,groupMass,groupVol,areaMass,diameter;
    std::vector<V> groupMomentum;
    std::vector<int> root,count;
    double shapeRatio=1.;
    unsigned lastBroken=~0u;
    bool updateArea=true;
    std::vector<Quaternion> q;
    V airImpulse{};
    double airWork=0,rollingLoss=0,wallLoss=0,groundLoss=0,groundDeflection=0,firstGround=-1,wallYMin=1.5,wallYMax=-1.5,wallZMin=2.8,wallZMax=0;
    double airDensity=1.27, airViscosity=1.70e-5, roll=.18,twist=.07;
    explicit Tail(int n):firstFloor(n,-1),volume(n),iceD(n),groupMass(n),groupVol(n),areaMass(n),diameter(n),
        groupMomentum(n),root(n),count(n),q(n) {}
    int representative(int i){
        while(root[i]!=i){root[i]=root[root[i]];i=root[i];}
        return i;
    }
    void geometry(Engine& s){
        if(lastBroken!=s.brokenCount){
            for(int i=0;i<s.N;++i)root[i]=i;
            for(const auto& bond:s.bonds)if(bond.damage<1)
                root[representative(bond.a)]=representative(bond.b);
            for(int i=0;i<s.N;++i)root[i]=representative(i);
            lastBroken=s.brokenCount;updateArea=true;
        }
        if(!updateArea)return;
        std::fill(groupVol.begin(),groupVol.end(),0.);
        std::fill(groupMass.begin(),groupMass.end(),0.);
        std::fill(count.begin(),count.end(),0);
        for(int i=0;i<s.N;i++){
            int g=root[i];groupMass[g]+=s.m[i];groupVol[g]+=volume[i];count[g]++;
        }
        constexpr double pi=3.141592653589793;
        for(int i=0;i<s.N;i++)if(count[i]){
            if(count[i]==1){
                diameter[i]=iceD[i]*sqrt(shapeRatio);
                areaMass[i]=1.5*shapeRatio/(917.*iceD[i]);
            }else{
                diameter[i]=std::cbrt(6*groupVol[i]/pi);
                areaMass[i]=pi*diameter[i]*diameter[i]/(4*groupMass[i]);
            }
        }
        updateArea=false;
    }
    void airStep(Engine& s,double h){
        geometry(s);
        std::fill(groupMomentum.begin(),groupMomentum.end(),V{});
        for(int i=0;i<s.N;i++)groupMomentum[root[i]]+=s.v[i]*s.m[i];
        for(int g=0;g<s.N;g++)if(count[g]){
            double mass=groupMass[g];
            V u=groupMomentum[g]*(1./mass);
            double speed=mag(u),re=airDensity*speed*diameter[g]/airViscosity;
            // Cd*speed has a finite Stokes limit at zero relative velocity.
            double cdSpeed=re<1000 ? (24*airViscosity/(airDensity*diameter[g]))*(1+.15*std::pow(re,.687)) : .44*speed;
            double rate=.5*airDensity*areaMass[g]*cdSpeed;
            V dv=u*std::expm1(-h*rate);
            groupMomentum[g]=dv;
            airImpulse+=dv*mass;
            airWork+=mass*(dot(u,dv)+.5*dot(dv,dv));
        }
        for(int i=0;i<s.N;i++)s.v[i]+=groupMomentum[root[i]];
    }
    V rollImpulse(V relative,V normal,double fn,double radius,double inertia,double dt){
        double spin=dot(relative,normal);
        V wr=relative-normal*spin;
        double wrn=mag(wr);
        return wr*(std::min(inertia,roll*fn*radius*dt/std::max(1.e-14,wrn)))+
            normal*(std::copysign(std::min(inertia*std::abs(spin),twist*fn*radius*dt),spin));
    }
    void advance(Engine& s,double dt,int steps){
        for(int n=0;n<steps;n++){
            // Still-air operator split, at most 0.14 ms between force evaluations.
            if(n%32==0)airStep(s,dt*std::min(32,steps-n));
            for(int i=0;i<s.N;i++){
                for(int p=0;p<2;p++){
                    V normal;double dist;if(!planeContact(p,s.x[i],s.r[i],normal,dist))continue;double dep=s.r[i]-dist;
                    V lever=normal*(-dist),u=s.v[i]+cross(s.w[i],lever);double vn=dot(u,normal);
                    double k=1.8*s.m[i]*1.e6/(220*s.h*s.h);
                    double fn=std::max(0.,k*dep-2*s.gammaW*sqrt(k*s.m[i])*vn);
                    if(!fn)continue;
                    V j=rollImpulse(s.w[i],normal,fn,s.r[i],s.I[i],dt);
                    rollingLoss+=dot(j,s.w[i])-.5*dot(j,j)/s.I[i];s.w[i]-=j*(1./s.I[i]);
                    u=s.v[i]+cross(s.w[i],lever);double ut=mag(u-normal*vn);
                    double loss=std::max(0.,(k*dep-fn)*vn)*dt+std::min(s.muW*fn,.23*s.m[i]*ut/dt)*ut*dt;
                    if(p==0){wallLoss+=loss;V at=s.x[i]+lever;wallYMin=std::min(wallYMin,at.y);wallYMax=std::max(wallYMax,at.y);wallZMin=std::min(wallZMin,at.z);wallZMax=std::max(wallZMax,at.z);} else {
                        groundLoss+=loss;groundDeflection=std::max(groundDeflection,dep);
                        if(firstFloor[i]<0)firstFloor[i]=s.clock;
                        if(firstGround<0)firstGround=s.clock;
                    }
                }
            }
            // Rolling and twisting of two unloaded grains exchange equal and opposite couples.
            for (const auto& pair:s.contacts){
                int i=pair.first,j=pair.second;V d=s.x[j]-s.x[i];double d2=dot(d,d),reach=s.r[i]+s.r[j];
                if(d2>=reach*reach || d2<1.e-20 || s.bonded(i,j))continue;
                double l=sqrt(d2);V norm=d*(1./l);double vn=dot(s.v[j]-s.v[i],norm);
                double k=.48*(s.m[i]+s.m[j])*1.e6/(220*s.h*s.h),mr=s.m[i]*s.m[j]/(s.m[i]+s.m[j]);
                double fn=std::max(0.,k*(reach-l)-2*s.gammaC*sqrt(k*mr)*vn);
                if(fn<=0)continue;
                V rel=s.w[j]-s.w[i];double ir=s.I[i]*s.I[j]/(s.I[i]+s.I[j]);
                V torque=rollImpulse(rel,norm,fn,std::min(s.r[i],s.r[j]),ir,dt);
                rollingLoss+=dot(torque,rel)-.5*dot(torque,torque)/ir;
                s.w[i]+=torque*(1./s.I[i]);s.w[j]-=torque*(1./s.I[j]);
            }
            s.step(dt);
            for(int i=0;i<s.N;i++){
                auto& a=q[i];V r=s.w[i]*(.5*dt),u={a.x,a.y,a.z};
                V v=u+r*a.w+cross(r,u);a.w-=dot(r,u);
                double inv=1./sqrt(dot(v,v)+a.w*a.w);
                a.x=v.x*inv;a.y=v.y*inv;a.z=v.z*inv;a.w*=inv;
            }
        }
    }
};
extern "C" {
Tail* snow_tail_start(Engine* s,const double* inertias){std::copy(inertias,inertias+s->N,s->I.begin());return new Tail(s->N);}
void snow_tail_air(Tail* t,Engine* s,const double* volume,const double* iceD,double ratio){
    std::copy(volume,volume+s->N,t->volume.begin());std::copy(iceD,iceD+s->N,t->iceD.begin());
    t->shapeRatio=ratio;t->updateArea=true;
}
void snow_tail_advance(Tail* t,Engine* s,double dt,int n){t->advance(*s,dt,n);}
void snow_tail_dump(Tail* t,Quaternion* q,double* floor,double* stats){
    std::copy(t->q.begin(),t->q.end(),q);std::copy(t->firstFloor.begin(),t->firstFloor.end(),floor);
    double vals[]={t->airImpulse.x,t->airImpulse.y,t->airImpulse.z,t->airWork,t->rollingLoss,t->wallLoss,
                   t->groundLoss,t->groundDeflection,t->firstGround,t->wallYMin,t->wallYMax,t->wallZMin,t->wallZMax};
    std::copy(vals,vals+13,stats);
}
void snow_tail_free(Tail* t){delete t;}
}
