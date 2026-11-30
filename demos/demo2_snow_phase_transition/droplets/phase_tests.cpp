// Exercise production phase, capacity and overflow functions, including a saturated column.
#define main snowform_cli
#include "solver.cpp"
#undef main
void near(double got,double expected,double absolute,const char *name){
 if(!std::isfinite(got)||std::abs(got-expected)>absolute)throw std::runtime_error(name);
}
int main(){
 Solver s;
 int j=(s.n/2)*s.n+s.n/2,a=j*s.k;
 double pore=s.vol[a]-s.m0[a]/s.ri;
 near(s.phase(.4*s.L*1e-6,1e-6,3e-6).l,.4e-6,1e-18,"enthalpy phase plateau");
 s.m[a]=.8*pore*s.rw;s.H[a]=s.m[a]*s.L;s.decode();
 near(s.capLeft[a],.2*pore*s.rw,1e-18,"liquid capacity");
 s.H[a]=0;s.relieve();s.decode();
 near(s.f[j],0,1e-18,"unsaturated freeze expels no water");
 near(s.ice[a]/s.ri/(.8*pore),1000./917.,1e-12,"phase volume expansion");
 near(s.capLeft[a],(pore-s.m[a]/s.ri)*s.rw,1e-18,"frozen capacity");
 // A full upper pore tentatively freezes, displacing exactly the excess in mobile water.
 s.m[a]=pore*s.rw;s.H[a]=0;double old=s.m[a];
 s.relieve();s.decode();
 near(s.ice[a]/s.ri,pore,1e-23,"ice occupies available void");
 near(s.f[j],old-pore*s.ri,1e-18,"outward displacement");
 near(s.m[a]+s.f[j],old,1e-18,"closed column mass");
 near(s.H[a]+s.fh[j],0,1e-13,"displaced liquid enthalpy");
 // Start with half the mobile water frozen, test the mixed-phase branch.
 s.f[j]=s.fh[j]=0;s.m[a]=old;s.H[a]=.5*old*s.L;double H0=s.H[a];
 s.relieve();s.decode();near(s.ice[a]/s.ri+s.liq[a]/s.rw,pore,1e-23,"mixed residual volume");
 near(s.H[a]+s.fh[j],H0,1e-13,"mixed enthalpy");near(s.m[a]+s.f[j],old,1e-18,"mixed mass");
 // Two stacked, saturated cells must relay excess through the upper neighbour.
 s.f[j]=s.fh[j]=0;double lower=s.vol[a+1]-s.m0[a+1]/s.ri;
 s.m[a]=pore*s.rw;s.H[a]=s.m[a]*s.L;
 s.m[a+1]=lower*s.rw;s.H[a+1]=0;
 double mass=s.m[a]+s.m[a+1],energy=s.H[a]+s.H[a+1];
 s.relieve();s.decode();
 near(s.m[a]+s.m[a+1]+s.f[j],mass,1e-18,"two-stage relay mass");
 near(s.H[a]+s.H[a+1]+s.fh[j],energy,1e-13,"two-stage relay enthalpy");
 near(s.f[j],lower*(s.rw-s.ri),1e-18,"upward migration through saturated neighbour");
 std::cout<<"PASS: enthalpy plateau, mixed-phase pore capacity, 9.05125% expansion, unforced dry surface, saturated relief and two-cell mass/enthalpy relay\n";
}
