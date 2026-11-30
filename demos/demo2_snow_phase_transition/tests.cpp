// Tiny controlled problems executed against the same operators used for the film.
#define main snowform_batch_entrypoint
#include "solver.cpp"
#undef main
int main(){
 Solver s;
 auto check=[](bool condition,const char* message){if(!condition)throw std::runtime_error(message);};
 auto p=s.phase(.4*s.L*.000001,.000001,.000003);
 check(p.t==0 && std::abs(p.l-.4e-6)<1e-18,"isothermal latent plateau");
 auto cold=s.phase(-.25,.000001,.000003);
 check(cold.l==0 && cold.t<0,"cold ice inversion");
 auto warm=s.phase(.000001*s.L+.003,.000001,.000003);
 check(warm.i==0 && warm.t>0,"warm water inversion");
 const int j=(s.n/2)*s.n+s.n/2,a=j*s.k+s.k/2;
 s.H[a]+=s.m0[a]*s.ci;double before=Solver::sum(s.H);s.decode();
 double ex=s.H[a]-s.k0[a]*(4*s.dz[j]+2*s.dx*s.dx/s.dz[j])*.001;
 s.heat(.001);
 check(std::abs(s.H[a]-ex)<1e-14,"point-source six-face Fourier flux");
 check(std::abs(Solver::sum(s.H)-before)<1e-12,"internal face cancellation");
 int bottom=j*s.k+s.k-1;s.m[bottom]=.5*(s.vol[bottom]-s.m0[bottom]/s.ri)*s.ri;s.H[bottom]=s.L*s.m[bottom];
 s.decode();double water=s.m[bottom];double energy=Solver::sum(s.H);s.transport(.01);
 check(s.out>0 && std::abs(Solver::sum(s.m)+s.out-water)<1e-17,"open bottom mass");
 check(std::abs(Solver::sum(s.H)+s.outH-energy)<1e-12,"advected energy at outlet");
 s.decode();for(int b=0;b<s.nv;b++)check(s.m[b]>=-1e-20&&s.capLeft[b]>=0,"capacity");
 std::cout<<"latent plateau, subzero/superzero inversion, six-face flux, insulated closure, outlet mass and advected energy: PASS\n";
}

