// Directional spectral energy diagnostic with independent reflected and transmitted paths. Coordinates in metres, DNI in W/m².
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
struct Vec {
    double x,y,z;
    double operator[](int k) const {return k==0?x:k==1?y:z;}
};
Vec operator+(Vec a,Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
Vec operator-(Vec a,Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
Vec operator*(Vec a,double s){return {a.x*s,a.y*s,a.z*s};}
double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec unit(Vec a){return a*(1./std::sqrt(dot(a,a)));}
struct Box {
    double lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
    void add(Vec p){for(int j=0;j<3;j++){lo[j]=std::min(lo[j],p[j]);hi[j]=std::max(hi[j],p[j]);}}
    bool intersects(Vec o,Vec inv,double far)const{
        double near=0.;for(int j=0;j<3;j++){
            double a=(lo[j]-o[j])*inv[j], b=(hi[j]-o[j])*inv[j];
            near=std::max(near,std::min(a,b));far=std::min(far,std::max(a,b));
            if(far<near) return false;
        } return true;
    }
};
struct Node{Box bounds;int l=-1,r=-1,first=0,last=0;};
struct Tree{
    const double *v; const int32_t *f;std::vector<int> ix;std::vector<Vec> center;std::vector<Node> ns;
    Vec vert(int id)const{return {v[id*3],v[id*3+1],v[id*3+2]};}
    Tree(const double *v0,const int32_t *f0,int n):v(v0),f(f0),ix(n),center(n){
        std::iota(ix.begin(),ix.end(),0);ns.reserve(n/2+4);
        for(int i=0;i<n;i++)center[i]=(vert(f[3*i])+vert(f[3*i+1])+vert(f[3*i+2]))*(1./3);
        build(0,n);
    }
    int build(int a,int b){
        Node node;Box cb;for(int k=a;k<b;k++){
            int j=ix[k];cb.add(center[j]);for(int d=0;d<3;d++)node.bounds.add(vert(f[3*j+d]));
        }
        int index=ns.size();ns.push_back(node);
        if(b-a<=8){ns[index].first=a;ns[index].last=b;return index;}
        int dim=0;for(int j=1;j<3;j++)if(cb.hi[j]-cb.lo[j]>cb.hi[dim]-cb.lo[dim])dim=j;
        int mid=(a+b)/2;std::nth_element(ix.begin()+a,ix.begin()+mid,ix.begin()+b,[&](int x,int y){return center[x][dim]<center[y][dim];});
        int l=build(a,mid),r=build(mid,b);ns[index].l=l;ns[index].r=r;return index;
    }
    int hit(Vec o,Vec ray,double& far,Vec& normal)const{
        int best=-1, count=1,stack[96]={0};
        auto inv=[](double q){return std::abs(q)<1e-22?std::copysign(1e22,q):1./q;};
        Vec rv={inv(ray.x),inv(ray.y),inv(ray.z)};
        while(count){
            const Node &node=ns[stack[--count]];
            if(!node.bounds.intersects(o,rv,far))continue;
            if(node.l>=0){stack[count++]=node.l;stack[count++]=node.r;continue;}
            for(int k=node.first;k<node.last;k++){
                int j=ix[k];Vec a=vert(f[3*j]),e1=vert(f[3*j+1])-a,e2=vert(f[3*j+2])-a;
                Vec hv=cross(ray,e2);double det=dot(e1,hv);
                if(std::abs(det)<1e-26)continue;
                Vec delta=o-a;double u=dot(delta,hv)/det;if(u<0||u>1)continue;
                Vec q=cross(delta,e1);double w=dot(ray,q)/det;if(w<0||w+u>1)continue;
                double t=dot(e2,q)/det;if(t<=5e-16||t>=far)continue;
                far=t;best=j;normal=unit(cross(e1,e2));
            }
        } return best;
    }
};
}
// Tags: 1 ice→air, 2 water→air, 3 water→ice. Normal points to material after arrow.
// Output power is deposited at the original basal cell of entry (separate unassigned bin).
extern "C" int trace(const double *vertices,const int32_t *faces,const int8_t *tags,
    const int32_t *owner,int nf,int nc,const double *sun,const double *alpha_i,const double *alpha_w,
    const double *weights,int bands,double pitch,double dni,double *output,double *stats){
    Tree tree(vertices,faces,nf);Vec s=unit({sun[0],sun[1],sun[2]});
    Vec u=unit(cross({0,0,1},s)), v=cross(s,u);
    double su=INFINITY,sv=INFINITY,eu=-INFINITY,ev=-INFINITY,h=-INFINITY;
    for(int j=0;j<nf;j++)for(int k=0;k<3;k++){Vec p=tree.vert(faces[3*j+k]);
        su=std::min(su,dot(p,u));eu=std::max(eu,dot(p,u));sv=std::min(sv,dot(p,v));ev=std::max(ev,dot(p,v));h=std::max(h,dot(p,s));}
    // A world-anchored ray grid gives wet and dry passes exactly the same quadrature.
    int ia=std::floor(su/pitch),ib=std::ceil(eu/pitch),ja=std::floor(sv/pitch),jb=std::ceil(ev/pitch);
    double pp=dni*pitch*pitch;
    const double index[3]={1.,1.311,1.333};
    struct Path { Vec o,dir; int medium,last,depth; std::vector<double> bands; };
    constexpr double cutoff=2.e-4;
    for(int i=ia;i<ib;i++)for(int j=ja;j<jb;j++){
        Vec origin=u*((i+.413)*pitch)+v*((j+.671)*pitch)+s*(h+1e-4);
        std::vector<Path> stack;
        Path primary{origin,s*(-1),0,-1,0,std::vector<double>(bands)};
        for(int n=0;n<bands;n++)primary.bands[n]=weights[n]*pp;
        stack.push_back(std::move(primary));
        while(!stack.empty()){
            Path path=std::move(stack.back());stack.pop_back();
            Vec o=path.o,ray=path.dir;
            int medium=path.medium,last=path.last;
            auto &spectral=path.bands;
            for(int step=path.depth;step<160;step++){
                double dist=1e20;Vec normal{};int hit=tree.hit(o,ray,dist,normal);
                if(hit<0){
                    if(step){
                        double energy=std::accumulate(spectral.begin(),spectral.end(),0.);
                        stats[medium?4:3]+=energy;if(medium)stats[8]+=energy;
                    }
                    break;
                }
                if(!step){stats[0]+=pp;stats[6]++;}
                int tag=tags[hit],inside=tag==1?1:2,outside=tag==3?1:0;
                double co=dot(normal,ray);int from=co<0?outside:inside, to=co<0?inside:outside;
                if(medium!=from){
                    double energy=std::accumulate(spectral.begin(),spectral.end(),0.);
                    stats[4]+=energy;stats[9]+=energy;stats[7]++;break;
                }
                if(medium){
                    const double *alpha=medium==1?alpha_i:alpha_w;
                    double absorbed=0;
                    for(int n=0;n<bands;n++){
                        double take=spectral[n]*(-std::expm1(-alpha[n]*(dist+1.5e-15)));
                        spectral[n]-=take;absorbed+=take;
                    }
                    int cell=last>=0?owner[last]:-1;
                    if(cell<0||cell>=nc)cell=owner[hit];
                    if(cell<0||cell>=nc)cell=nc;
                    output[(medium-1)*(nc+1)+cell]+=absorbed;stats[medium]+=absorbed;
                }
                if(co>0)normal=normal*(-1);co=std::abs(co);
                double eta=index[from]/index[to],sq=1.-eta*eta*(1.-co*co);
                o=o+ray*dist;
                Vec reflected=unit(ray+normal*(2*co));
                if(sq<=0)ray=reflected;
                else{
                    double ctr=std::sqrt(sq);
                    double rs=(index[from]*co-index[to]*ctr)/(index[from]*co+index[to]*ctr);
                    double rp=(index[from]*ctr-index[to]*co)/(index[from]*ctr+index[to]*co);
                    double R=.5*(rs*rs+rp*rp);
                    double energy=std::accumulate(spectral.begin(),spectral.end(),0.);
                    if(energy*R>cutoff*pp && step+1<160){
                        Path reflection{o+reflected*1.5e-15,reflected,from,hit,step+1,spectral};
                        for(double &p:reflection.bands)p*=R;
                        stack.push_back(std::move(reflection));
                    }else stats[5]+=energy*R;
                    for(double &p:spectral)p*=1.-R;
                    ray=unit(ray*eta+normal*(eta*co-ctr));medium=to;
                    if(energy*(1.-R)<cutoff*pp){stats[5]+=energy*(1.-R);break;}
                }
                last=hit;o=o+ray*1.5e-15;
                if(step==159){
                    double energy=std::accumulate(spectral.begin(),spectral.end(),0.);
                    stats[4]+=energy;stats[10]+=energy;stats[7]++;
                }
            }
        }
    }
    return 0;
}
