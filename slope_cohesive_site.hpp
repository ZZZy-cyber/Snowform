// Corotating cohesive-site contact. Gradients include the four nodes defining
// the moving face normal. Coincident DOFs are aggregated before mass inversion.
struct ContactSite {
    int count=0, id[6]{};
    V gn[6]{},gt[6]{};
    double gap_n=0,gap_t=0,vn=0,vt=0,wnn=0,wtt=0,wnt=0;
    void add(int i,V normalGradient,V tangentGradient){
        for(int k=0;k<count;k++)if(id[k]==i){
            gn[k]+=normalGradient;gt[k]+=tangentGradient;return;
        }
        id[count]=i;gn[count]=normalGradient;gt[count]=tangentGradient;count++;
    }
};
static ContactSite site_state(const V*x,const V*v,const double*m,int a,int b,const int*o){
    ContactSite s;
    const V ab=x[b]-x[a],edge=x[o[1]]-x[o[0]]+x[o[3]]-x[o[2]];
    const double L=edge.len();const V t=edge*(1/L),n=normal(t);
    s.gap_n=ab.dot(n);s.gap_t=ab.dot(t);
    const V rot={-ab.z,ab.x};
    const V bn=(rot-t*rot.dot(t))*(1/L),bt=(ab-t*ab.dot(t))*(1/L);
    s.add(a,n*(-1.),t*(-1.));s.add(b,n,t);
    s.add(o[0],bn*(-1.),bt*(-1.));s.add(o[1],bn,bt);
    s.add(o[2],bn*(-1.),bt*(-1.));s.add(o[3],bn,bt);
    for(int k=0;k<s.count;k++){
        const double inv=1./m[s.id[k]];
        s.vn+=s.gn[k].dot(v[s.id[k]]);s.vt+=s.gt[k].dot(v[s.id[k]]);
        s.wnn+=s.gn[k].dot(s.gn[k])*inv;s.wtt+=s.gt[k].dot(s.gt[k])*inv;
        s.wnt+=s.gn[k].dot(s.gt[k])*inv;
    }
    return s;
}
// mode 0 reads kinematics, 1 resolves position and velocity at closure, 2 only
// advances the velocity constraint on a persistent contact before advection.
static void resolve_site(V*x,V*v,const double*m,const ContactSite&s,double mu,int mode,double*out){
    out[0]=s.gap_n;out[1]=s.gap_t;out[2]=s.vn;out[3]=s.vt;
    out[4]=s.wnn;out[5]=s.wtt;out[6]=s.wnt;out[7]=out[8]=out[9]=0.;
    if(mode==0 || (mode==1?s.gap_n>=0.:s.gap_n>1e-12))return;
    double jn=0.,jt=0.;
    if(s.vn<0.){
        jn=-s.vn/s.wnn;
        if(mu>0.){
            const double det=s.wnn*s.wtt-s.wnt*s.wnt;
            const double stick_n=(-s.vn*s.wtt+s.vt*s.wnt)/det;
            const double stick_t=(-s.vt*s.wnn+s.vn*s.wnt)/det;
            if(stick_n>=0. && std::abs(stick_t)<=mu*stick_n){
                jn=stick_n;jt=stick_t;
            }else{
                double sign=std::copysign(1.,s.vt+s.wnt*jn);
                double denom=s.wnn-sign*mu*s.wnt;
                if(denom>0.){jn=-s.vn/denom;jt=-sign*mu*jn;}
            }
        }
    }
    out[7]=jn;out[8]=jt;
    out[9]=-(jn*s.vn+jt*s.vt+.5*(s.wnn*jn*jn+2*s.wnt*jn*jt+s.wtt*jt*jt));
    for(int k=0;k<s.count;k++){
        int i=s.id[k];double inv=1./m[i];
        if(mode==1)x[i]+=s.gn[k]*(-s.gap_n*inv/s.wnn);
        v[i]+=(s.gn[k]*jn+s.gt[k]*jt)*inv;
    }
}
extern "C" void objective_station(int n,V*x,V*v,const double*m,int a,int b,const int*o,
                                   double mu,int mode,double*out,double*grad){
    const ContactSite s=site_state(x,v,m,a,b,o);
    if(grad){
        std::fill(grad,grad+4*n,0.);
        for(int k=0;k<s.count;k++){
            int i=4*s.id[k];grad[i]=s.gn[k].x;grad[i+1]=s.gn[k].z;
            grad[i+2]=s.gt[k].x;grad[i+3]=s.gt[k].z;
        }
    }
    resolve_site(x,v,m,s,mu,mode,out);
}
static void dynamic_site(V*x,V*v,const double*m,int a,int b,const int*o,double mu,int mode,double*ledger){
    const ContactSite s=site_state(x,v,m,a,b,o);
    double out[10];resolve_site(x,v,m,s,mu,mode,out);
    ledger[6]+=out[9];ledger[11]+=out[7];ledger[12]+=std::abs(out[8]);ledger[13]+=(out[7]>0.);
}

