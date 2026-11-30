int a=b.a,j=b.b;V dx=x[j]-x[a];double l=mag(dx);if(b.damage>=1 && l>=b.L*(1+b.plastic))return;V n=dx*(1./l);
    double normalRate=dot(v[j]-v[a],n);
    V rel=v[j]-v[a]-cross(w[j]+w[a],n)*(.5*l);
    V slip=rel-n*dot(rel,n);
    V twist=cross(b.normal,n);
    b.tang+=cross(twist,b.tang);b.tang-=n*dot(b.tang,n);b.normal=n;b.tang+=slip*dt;
    double elong=l-b.L*(1+b.plastic), critical=(cap0+capH*(initialAlpha-3*b.plastic))*b.A;
    if(elong< -critical/b.k && b.plastic> -maxplastic){
       double dp=minimum(b.plastic+maxplastic,(-elong-critical/b.k)/(b.L+3*capH*b.A/b.k));
       b.plastic-=dp;plasticWork+=(critical+1.5*capH*b.A*dp)*b.L*dp;elong+=dp*b.L;
    }
    double tension=maximum(0.,elong),compression=-minimum(0.,elong)*b.k;
    double strength=b.ft*b.A, onset=strength/b.k, end=maximum(1.03*onset,2*b.gc/b.ft);
    double delta=sqrt(tension*tension+ks*dot(b.tang,b.tang));
    if(delta>onset && b.damage<1){
      double d=clip(end*(delta-onset)/(delta*(end-onset)),b.damage,1.);
      if(d>b.damage){
        // Exact area under the linear loading/unloading envelope (work per failed bond).
        auto dissipated=[&](double D){double ratio=onset*end/(end-D*(end-onset));return .5*strength*end*(ratio-onset)/(end-onset);};
        fracture+=dissipated(d)-dissipated(b.damage);if(d>=1 && b.damage<1)++brokenCount; b.damage=d;
        if(d==1 && firstBreak<0)firstBreak=clock;
      }
    }
    double live=1-b.damage, kt=b.k*ks*live;
    double damping=2*gamma*sqrt(b.k*m[a]*m[j]/(m[a]+m[j]))*(elong<0?1:live);
    V tangent=b.tang*kt;
    V f=n*(b.k*(elong<0?elong:elong*live)+damping*normalRate)+tangent;
    visc+=dt*damping*normalRate*normalRate;
    bondForce[e]=f;bondTorque[e]=cross(n,f)*(.5*l);
    E+=.5*b.k*(minimum(0.,elong)*minimum(0.,elong)+live*tension*tension)+.5*kt*dot(b.tang,b.tang);