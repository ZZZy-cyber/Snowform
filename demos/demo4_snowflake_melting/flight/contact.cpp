// Minimum vertical separation of opposing piecewise-planar ice and snow surfaces.
// A linear height difference attains its extremum at a vertex of the XY overlap polygon.
#include <algorithm>
#include <cmath>
#include <limits>
struct V { double x,y,z; };
V sub(V a,V b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
V cross(V a,V b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double det(V a,V b) {return a.x*b.y-a.y*b.x;}
V at(V a,V b,double t) {return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z)};}
bool atxy(V p,const V *f,V n,double &z) {
    auto a=sub(f[1],f[0]),b=sub(f[2],f[0]),c=sub(p,f[0]);
    double u=det(c,b)/n.z,v=det(a,c)/n.z;
    if(u < -1e-9 || v < -1e-9 || u+v>1.+1e-9) return false;
    z=f[0].z+u*a.z+v*b.z;return true;
}
int cell(const double* a,int n,double x) {
    return std::clamp(int(std::upper_bound(a,a+n,x)-a)-1,0,n-2);
}
extern "C" void contact(const double *p_,const int*faces,int nt,const double *axis_x,int nx,
    const double *axis_y,int ny,const double *h,double bx,double bin,int count,double *out) {
    auto p=reinterpret_cast<const V*>(p_);
    for(int i=0;i<count*count;i++)out[7*i]=std::numeric_limits<double>::infinity();
    double best=std::numeric_limits<double>::infinity();
    const double band=45e-6;
    auto record=[&](V ice,double gz,V normal) {
        int x=std::clamp(int(std::floor((ice.x-bx)/bin)),0,count-1);
        int y=std::clamp(int(std::floor((ice.y-bx)/bin)),0,count-1);
        auto o=out+7*(y*count+x);
        double gap=ice.z-gz;
        best=std::min(best,gap);
        if(gap>=o[0])return;
        double len=std::sqrt(normal.x*normal.x+normal.y*normal.y+normal.z*normal.z);
        if(normal.z<0)len=-len;
        o[0]=gap;o[1]=ice.x;o[2]=ice.y;o[3]=ice.z;
        o[4]=normal.x/len;o[5]=normal.y/len;o[6]=normal.z/len;
    };
    for(int k=0;k<nt;k++) {
        V f[3]={p[faces[k*3]],p[faces[k*3+1]],p[faces[k*3+2]]};
        V fn=cross(sub(f[1],f[0]),sub(f[2],f[0]));
        if(fn.z>=-1e-26)continue;
        int i0=cell(axis_x,nx,std::min({f[0].x,f[1].x,f[2].x}));
        int i1=cell(axis_x,nx,std::max({f[0].x,f[1].x,f[2].x}));
        int j0=cell(axis_y,ny,std::min({f[0].y,f[1].y,f[2].y}));
        int j1=cell(axis_y,ny,std::max({f[0].y,f[1].y,f[2].y}));
        double low=std::min({f[0].z,f[1].z,f[2].z});
        for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
            V a={axis_x[i],axis_y[j],h[j*nx+i]},b={axis_x[i+1],a.y,h[j*nx+i+1]};
            V c={b.x,axis_y[j+1],h[(j+1)*nx+i+1]},d={a.x,c.y,h[(j+1)*nx+i]};
            if(low-std::max({a.z,b.z,c.z,d.z})>best+band)continue;
            for(int half=0;half<2;half++) {
                V g[3]={a,half?c:b,half?d:c};
                V gn=cross(sub(g[1],g[0]),sub(g[2],g[0]));
                for(int l=0;l<3;l++){
                    double z;
                    if(atxy(f[l],g,gn,z))record(f[l],z,gn);
                    if(atxy(g[l],f,fn,z))record({g[l].x,g[l].y,z},g[l].z,fn);
                }
                for(int l=0;l<3;l++)for(int m=0;m<3;m++){
                    V a=sub(f[(l+1)%3],f[l]),b=sub(g[(m+1)%3],g[m]),c=sub(g[m],f[l]);
                    double denom=det(a,b);
                    if(std::abs(denom)<1e-27)continue;
                    double s=det(c,b)/denom,t=det(c,a)/denom;
                    if(s<=0.||s>=1.||t<=0.||t>=1.)continue;
                    V n=cross(a,b);
                    record(at(f[l],f[(l+1)%3],s),at(g[m],g[(m+1)%3],t).z,n);
                }
            }
        }
    }
}
