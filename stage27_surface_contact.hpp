// Deformed polylines reconstructed from registered material traces on each lip.
// Reference arrays are ordered along the crack. This contact searches geometrically
// overlapping intervals after slip; an opposing point need not have the same X.
struct SurfaceSample {V x;std::vector<std::pair<int,double>> terms;};
void surface_contacts(int n,const double* X,const double* x,const double* F,
    const std::vector<std::array<Weight,9>>& shape,const std::vector<Node>& g,
    int count,const double* ref,const int* support,const double* weights,const double* offsets,
    const int* bins,double dx,double dt,double mu,std::vector<Constraint>&contacts,double* log){
    std::vector<std::array<SurfaceSample,2>> lip(count);
    for(int h=0;h<count;h++)for(int s=0;s<2;s++){
        auto &sample=lip[h][s];Constraint temp;
        for(int k=0;k<4;k++){
            int a=8*h+4*s+k,p=support[a];double w=weights[a];
            V r=mv(F+4*p,rd(ref+2*h)+rd(offsets+4*h+2*s)-rd(X+2*p));
            sample.x+=(rd(x+2*p)+r)*w;
            for(auto q:shape[p])if(q.w>1e-15)term(temp,q.id,w*(q.w+dot(q.grad,r)));
        }
        sample.terms=std::move(temp.terms);
    }
    log[19]=std::numeric_limits<double>::infinity();
    // Both vertex-to-edge sweeps also cover end points under finite rotations.
    for(int h=0;h<count;h++)for(int s=0;s<2;s++){
        const auto &sample=lip[h][s];double best=std::numeric_limits<double>::infinity(),xi=0;int jbest=-1;
        for(int j=0;j<count-1;j++){
            auto a=lip[j][1-s].x,b=lip[j+1][1-s].x;V d=b-a;
            double h2=dot(d,d);if(h2<1.e-24)continue;
            double u=dot(sample.x-a,d)/h2;
            // A face normal is work-conjugate only when its line of action passes
            // through the closest point. A clamped exterior projection introduces
            // a false couple even with zero friction. Both lips are swept.
            if(u<0||u>1)continue;
            u=std::clamp(u,0.,1.);V sep=sample.x-(a+d*u);double r2=dot(sep,sep);
            if(r2<best){jbest=j;best=r2;xi=u;}
        }
        if(jbest<0)continue;
        auto &sa=lip[jbest][1-s],&sb=lip[jbest+1][1-s];
        V t=sb.x-sa.x;t=t*(1./mag(t));V nrm=perp(t);
        V qs=sample.x-(sa.x*(1-xi)+sb.x*xi);
        double sign=s?1.:-1.;
        double gap=sign*dot(qs,nrm);
        if(best>4*dx*dx)continue;
        log[19]=std::min(log[19],gap);log[8]=std::max(log[8],std::max(0.,-gap));
        if(gap>.12*dx)continue;
        Constraint c;c.kind=1;c.n=nrm;c.t=t;c.g=gap;c.mu=mu;c.station=bins[h];
        for(auto q:sample.terms)term(c,q.first,sign*q.second);
        for(auto q:sa.terms)term(c,q.first,-sign*(1-xi)*q.second);
        for(auto q:sb.terms)term(c,q.first,-sign*xi*q.second);
        contacts.push_back(std::move(c));
    }
    if(!std::isfinite(log[19]))log[19]=0.;
}
