// Signed vertical column integral on the exact overlapping P1 triangulations.
// Geometry is in millimetres in this narrow standalone numerical check.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

struct V {double x,y,z;};
using Tri=std::array<V,3>;
using Poly=std::vector<V>;
double orient(const V&a,const V&b,const V&p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
template<class Half> Poly clip(const Poly&in,const Half&half){
    Poly out;if(in.empty())return out;V a=in.back();double va=half(a);
    for(const V&b:in){
        const double vb=half(b);
        if((va>0)!=(vb>0)){double u=va/(va-vb);out.push_back({a.x+u*(b.x-a.x),a.y+u*(b.y-a.y),a.z+u*(b.z-a.z)});}
        if(vb>=0)out.push_back(b);a=b;va=vb;
    }
    return out;
}
std::array<double,4> bounds(const Tri&t){
    return {std::min({t[0].x,t[1].x,t[2].x}),std::max({t[0].x,t[1].x,t[2].x}),std::min({t[0].y,t[1].y,t[2].y}),std::max({t[0].y,t[1].y,t[2].y})};
}
double column(const Poly&p,const Tri&t){
    const double det=orient(t[0],t[1],t[2]);
    auto dz=[&](const V&v){return (t[0].z-v.z)+(orient(t[0],v,t[2])*(t[1].z-t[0].z)+orient(t[0],t[1],v)*(t[2].z-t[0].z))/det;};
    Poly cut=clip(p,dz);if(cut.size()<3)return 0.;
    double x=0.;for(size_t i=1;i+1<cut.size();++i){
        x+=orient(cut[0],cut[i],cut[i+1])*(-dz(cut[0])-dz(cut[i])-dz(cut[i+1]))/6.;
    }
    return x;
}
std::vector<Tri> load(std::ifstream &f){int64_t n;f.read((char*)&n,8);std::vector<Tri> t(n);f.read((char*)t.data(),n*sizeof(Tri));return t;}
int main(int argc,char**argv){
    std::ifstream f(argv[1],std::ios::binary);auto top=load(f),bot=load(f),water=load(f);
    double xmin=1e6,xmax=-1e6,ymin=1e6,ymax=-1e6,size=.055;
    for(auto&t:top){auto b=bounds(t);xmin=std::min(xmin,b[0]);xmax=std::max(xmax,b[1]);ymin=std::min(ymin,b[2]);ymax=std::max(ymax,b[3]);}
    int nx=1+(int)((xmax-xmin)/size),ny=1+(int)((ymax-ymin)/size);
    auto gx=[&](double x){return std::clamp((int)((x-xmin)/size),0,nx-1);};
    auto gy=[&](double x){return std::clamp((int)((x-ymin)/size),0,ny-1);};
    std::vector<std::vector<int>> grid(nx*ny);
    for(int j=0;j<(int)top.size();++j){auto b=bounds(top[j]);for(int y=gy(b[2]);y<=gy(b[3]);y++)for(int x=gx(b[0]);x<=gx(b[1]);x++)grid[y*nx+x].push_back(j);}
    std::vector<int> seen(top.size(),-1);long double volume=0,absolute=0;long long count=0;
    for(int i=0;i<(int)water.size();i++){
        const Tri&w=water[i];auto b=bounds(w);
        if(std::abs(orient(w[0],w[1],w[2]))<1e-20)continue;
        for(int y=gy(b[2]);y<=gy(b[3]);y++)for(int x=gx(b[0]);x<=gx(b[1]);x++)for(int j:grid[y*nx+x]){
            if(seen[j]==i)continue;seen[j]=i;const Tri&t=top[j];
            auto bx=bounds(t);if(b[0]>bx[1]||b[1]<bx[0]||b[2]>bx[3]||b[3]<bx[2])continue;
            Poly p{w[0],w[1],w[2]};
            for(int k=0;k<3;k++)p=clip(p,[&](const V&v){return orient(t[k],t[(k+1)%3],v);});
            if(p.size()<3)continue;double part=column(p,t)-column(p,bot[j]);volume+=part;absolute+=std::abs(part);count++;
        }
    }
    std::cout<<std::setprecision(16)<<(double)volume<<" "<<(double)absolute<<" "<<count<<"\n";
}
