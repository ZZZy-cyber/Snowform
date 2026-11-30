// Complementary Hencky elasticity plus unilateral tensile compliance.
// In principal axes E*e_i=(1+nu)*t_i-nu*sum(t)+(1/g-1)*max(t_i,0).
// The active set is contiguous in sorted principal stretch order.
struct Split { Vec intact,plus,stress; double u,drive,mean,q; };
inline Split split(const Vec& dev,double ev,double G,double lam,double loss){
    const double nu=lam/(2*(lam+G)), E=2*G*(1+nu),g=1-loss;
    Vec strain{},sorted{};Split s{};
    for(int i=0;i<3;++i)strain[i]=dev[i]+ev/3;
    sorted=strain;std::sort(sorted.begin(),sorted.end());
    const double neg=1/(1+nu),pos=g/(1+nu*g);
    double scaled_sum=0;
    for(int k=0;k<=3;k++){
        double rhs=0;
        for(int i=0;i<3;i++)rhs+=sorted[i]*(i<k?neg:pos);
        scaled_sum=rhs/(1-nu*(k*neg+(3-k)*pos));
        if(k==3 || sorted[k]+nu*scaled_sum>=0)break;
    }
    for(int i=0;i<3;i++){
        double y=strain[i]+nu*scaled_sum;
        // eff stays defined for g=0; the macroscopic tensile stress is zero.
        s.plus[i]=E*std::max(0.,y)/(1+nu*g);
        s.stress[i]=g*s.plus[i]+E*neg*std::min(0.,y);
        s.intact[i]=2*G*dev[i]+(lam+2*G/3)*ev;
        s.u+=.5*s.stress[i]*strain[i];
        s.drive+=.5*s.plus[i]*s.plus[i]/E;
    }
    s.mean=sum(s.stress)/3;for(double v:s.stress)s.q+=.5*(v-s.mean)*(v-s.mean);
    s.q=std::sqrt(s.q);return s;
}

