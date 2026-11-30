// Exact local separation bounds for a displaced free facet and fixed native ice.
#include "../feedback/trace.cpp"
namespace {
double normsq(Vec a){return dot(a,a);}
double point_seg(Vec p,Vec a,Vec b){
    Vec d=b-a;double t=std::clamp(dot(p-a,d)/std::max(normsq(d),1e-60),0.,1.);
    return normsq(p-(a+d*t));
}
double point_tri(Vec p,const Vec q[3]){
    Vec a=q[0],ab=q[1]-a,ac=q[2]-a,n=cross(ab,ac);double nn=normsq(n);
    Vec pp=p-n*(dot(p-a,n)/std::max(nn,1e-90));
    if(nn>1e-70 && dot(cross(ab,pp-a),n)>=0 && dot(cross(q[2]-q[1],pp-q[1]),n)>=0 &&
        dot(cross(a-q[2],pp-q[2]),n)>=0)return normsq(p-pp);
    return std::min({point_seg(p,q[0],q[1]),point_seg(p,q[1],q[2]),point_seg(p,q[2],q[0])});
}
double segseg(Vec a,Vec b,Vec c,Vec d){
    Vec m=b-a,n=d-c,k=a-c;double A=dot(m,m),B=dot(m,n),C=dot(n,n),D=dot(m,k),E=dot(n,k);
    double den=A*C-B*B;
    if(den>1e-16*A*C&&den>1e-72){
        double s=(B*E-C*D)/den,t=(A*E-B*D)/den;
        if(s>=0&&s<=1&&t>=0&&t<=1)return normsq(k+m*s-n*t);
    }
    return std::min({point_seg(a,c,d),point_seg(b,c,d),point_seg(c,a,b),point_seg(d,a,b)});
}
bool pierce(Vec a,Vec b,const Vec v[3]){
    Vec ray=b-a,e1=v[1]-v[0],e2=v[2]-v[0],p=cross(ray,e2),w=a-v[0];
    double det=dot(e1,p);if(std::abs(det)<1e-40)return false;
    double u=dot(w,p)/det;Vec q=cross(w,e1);double t=dot(e2,q)/det,w2=dot(ray,q)/det;
    return u>=0&&w2>=0&&u+w2<=1&&t>=0&&t<=1;
}
double tripair(const Vec a[3],const Vec b[3],double best){
    for(int i=0;i<3;i++){
        if(pierce(a[i],a[(i+1)%3],b)||pierce(b[i],b[(i+1)%3],a))return 0.;
        best=std::min({best,point_tri(a[i],b),point_tri(b[i],a)});
        for(int j=0;j<3;j++)best=std::min(best,segseg(a[i],a[(i+1)%3],b[j],b[(j+1)%3]));
    }
    return best;
}
double boxgap(const Box& a,const Box& b){
    double sum=0;for(int j=0;j<3;j++){double g=std::max({0.,a.lo[j]-b.hi[j],b.lo[j]-a.hi[j]});sum+=g*g;}return sum;
}
}
extern "C" void fixed_clearance(const double* iv,const int32_t* it,int nf,const double* query,int nq,double cap,double *out){
    Tree tree(iv,it,nf);
    for(int k=0;k<nq;k++){
        Vec q[3];Box qb;for(int i=0;i<3;i++){const double* x=query+9*k+3*i;q[i]={x[0],x[1],x[2]};qb.add(q[i]);}
        double best=cap*cap;int count=1,stack[96]={0};
        while(count&&best>1e-36){
            const Node& nd=tree.ns[stack[--count]];if(boxgap(qb,nd.bounds)>=best)continue;
            if(nd.l>=0){stack[count++]=nd.l;stack[count++]=nd.r;continue;}
            for(int i=nd.first;i<nd.last;i++){
                const int j=tree.ix[i];Vec b[3]={tree.vert(it[3*j]),tree.vert(it[3*j+1]),tree.vert(it[3*j+2])};
                Box bb;for(auto p:b)bb.add(p);if(boxgap(qb,bb)<best)best=tripair(q,b,best);
                if(best<1e-36)break;
            }
        }out[k]=std::sqrt(best);
    }
}
namespace {
bool separated(Vec axis,const Vec p[6],const Vec b[3]){
    double len=std::sqrt(normsq(axis));if(len<1.e-26)return false;
    double lo=0,hi=0;for(int i=1;i<6;i++){double s=dot(p[i]-p[0],axis);lo=std::min(lo,s);hi=std::max(hi,s);}
    double L=INFINITY,H=-INFINITY;for(int i=0;i<3;i++){double s=dot(b[i]-p[0],axis);L=std::min(L,s);H=std::max(H,s);}
    return hi<=L+len*5e-14||H<=lo+len*5e-14;
}
bool sweeps_triangle(const Vec p[6],const Vec b[3]){
    if(separated(cross(b[1]-b[0],b[2]-b[0]),p,b))return false;
    for(int i=0;i<6;i++)for(int j=i+1;j<6;j++){
        Vec edge=p[j]-p[i];
        for(int k=0;k<3;k++)if(separated(cross(edge,b[(k+1)%3]-b[k]),p,b))return false;
        for(int k=j+1;k<6;k++)if(separated(cross(edge,p[k]-p[i]),p,b))return false;
    }
    return true;
}
}
extern "C" void* collider_tree(const double *v,const int32_t *f,int nf){return new Tree(v,f,nf);}
extern "C" void collider_drop(void *t){delete static_cast<Tree*>(t);}
extern "C" void swept_contact(void* ptr,const double* start,const double* end,int nq,uint8_t* blocked){
    Tree& tr=*static_cast<Tree*>(ptr);
    for(int k=0;k<nq;k++){
        const double* vv[2]={start+k*9,end+k*9};Vec p[6];Box qb;
        for(int j=0;j<6;j++){const double* v=vv[j/3]+3*(j%3);p[j]={v[0],v[1],v[2]};qb.add(p[j]);}
        int n=1,stack[96]={0};blocked[k]=0;
        while(n&&!blocked[k]){
            const Node& nd=tr.ns[stack[--n]];if(boxgap(qb,nd.bounds)>1e-36)continue;
            if(nd.l>=0){stack[n++]=nd.l;stack[n++]=nd.r;continue;}
            for(int i=nd.first;i<nd.last;i++){
                int j=tr.ix[i];Vec b[3]={tr.vert(tr.f[j*3]),tr.vert(tr.f[j*3+1]),tr.vert(tr.f[j*3+2])};
                Box bb;for(auto x:b)bb.add(x);
                if(boxgap(qb,bb)<1e-36&&sweeps_triangle(p,b)){blocked[k]=1;break;}
            }
        }
    }
}
namespace {
bool separate_both(Vec axis,const Vec a[6],const Vec b[6]){
    double len=std::sqrt(normsq(axis));if(len<1e-26)return false;
    double lo=0.,hi=0.,L=INFINITY,H=-INFINITY;
    for(int j=0;j<6;j++){double y=dot(a[j]-a[0],axis),x=dot(b[j]-a[0],axis);lo=std::min(lo,y);hi=std::max(hi,y);L=std::min(L,x);H=std::max(H,x);}
    return hi<=L+len*5e-14||H<=lo+len*5e-14;
}
bool overlap_both(const Vec a[6],const Vec b[6]){
    for(int i=0;i<6;i++)for(int j=i+1;j<6;j++)for(int k=j+1;k<6;k++)
        if(separate_both(cross(a[j]-a[i],a[k]-a[i]),a,b)||separate_both(cross(b[j]-b[i],b[k]-b[i]),a,b))return false;
    for(int i=0;i<6;i++)for(int j=i+1;j<6;j++)for(int k=0;k<6;k++)for(int l=k+1;l<6;l++)
        if(separate_both(cross(a[j]-a[i],b[l]-b[k]),a,b))return false;
    return true;
}
}
extern "C" void swept_liquid(void* ptr,const double* moved,const int32_t* index,int nq,double reach,uint8_t* blocked){
    Tree& t=*static_cast<Tree*>(ptr);
    auto face=[&](int i,Vec b[6],Box& bounds){
        for(int j=0;j<3;j++){int id=t.f[3*i+j];b[j]=t.vert(id);const double* p=moved+3*id;b[3+j]={p[0],p[1],p[2]};bounds.add(b[j]);bounds.add(b[3+j]);}};
    for(int k=0;k<nq;k++){
        int qi=index[k];Vec a[6];Box ab;face(qi,a,ab);Box search=ab;
        for(int d=0;d<3;d++){search.lo[d]-=reach;search.hi[d]+=reach;}
        int n=1,stack[96]={0};blocked[k]=0;
        while(n&&!blocked[k]){
            const Node& node=t.ns[stack[--n]];if(boxgap(search,node.bounds)>1e-36)continue;
            if(node.l>=0){stack[n++]=node.l;stack[n++]=node.r;continue;}
            for(int j=node.first;j<node.last;j++){
                int f=t.ix[j];bool common=false;
                for(int x=0;x<3;x++)for(int y=0;y<3;y++)common|=t.f[qi*3+x]==t.f[f*3+y];
                if(common)continue;
                Vec b[6];Box bb;face(f,b,bb);
                if(boxgap(ab,bb)<1.e-36&&overlap_both(a,b)){blocked[k]=1;break;}
            }
        }
    }
}
