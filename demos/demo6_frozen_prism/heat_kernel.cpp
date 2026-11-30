// Cell-integrated ice enthalpy, referenced to solid ice at 0 C.
// Melt leaves its reference cell at the fusion enthalpy and joins the bath.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
extern "C" void advance(int n, double dx, double dt, int steps, double cut,
                        double* mass, const double* bulk, double* H, const double* z,
                        double* bathMass, double* bathTemperature, double* airEnergy){
    const int count=n*n*n;
    const double ci=2100, cw=4180, L=333500, k=2.2;
    std::vector<double> f(count),T(count),Q(count);
    const std::array<int,3> stride={n*n,n,1};
    for(int step=0;step<steps;++step){
        double toIce=0, fromAir=0, melt=0;
        for(int a=0;a<count;++a){
            f[a]=mass[a]/bulk[a];
            T[a]=mass[a]>0 ? std::min(0.,H[a]/(ci*mass[a])) : 0.;
            Q[a]=0;
        }
        // The supplied domain has an empty halo on every side.
        for(int a=n*n+n+1;a<count-n*n-n-1;++a){
            for(int strideAxis:stride){
                const int b=a+strideAxis;
                const double shared=std::min(f[a],f[b]);
                const double conduction=dt*k*dx*shared*(T[b]-T[a]);
                Q[a]+=conduction;
                Q[b]-=conduction;
                const int exposed=f[a]>f[b]?a:b;
                const double area=dx*dx*std::abs(f[a]-f[b]);
                if(area==0) continue;
                const double wet=std::clamp(.5+(cut-z[exposed])/dx,0.,1.);
                // Churchill-Chu mean Nu, vertical plate approximation for wet faces.
                const double contrast=std::max(0.,*bathTemperature-T[exposed]);
                const double Ra=9.81*.00018*contrast*.05*.05*.05/(1.3e-6*1.43e-7);
                const double Nu=.68+.670*std::pow(Ra,.25)/std::pow(1+std::pow(.492/9.1,9./16),4./9);
                const double heat=dt*area*wet*(Nu*.6/.05)*contrast;
                const double gas=dt*area*(1-wet)*7*(22-T[exposed]);
                Q[exposed]+=heat+gas;
                toIce+=heat;
                fromAir+=gas;
            }
        }
        double excess=0;
        for(int a=0;a<count;++a){
            if(mass[a]==0)continue;
            H[a]+=Q[a];
            const double dm=std::clamp(H[a]/L,0.,mass[a]);
            if(dm>0){
                melt+=dm;
                mass[a]-=dm;
                H[a]-=L*dm;
                if(mass[a]==0){excess+=H[a];H[a]=0.;}
            }
        }
        const double bathHeat=*bathMass*cw*(*bathTemperature)-toIce+excess;
        *bathMass+=melt;
        *bathTemperature=bathHeat/(*bathMass*cw);
        *airEnergy+=fromAir;
    }
}
