// Minimum signed vertical gap of two triangulated height fields. Their difference is
// affine on every clipped triangle pair; its extrema occur at overlap polygon vertices.
#include <algorithm>
#include <cmath>
#include <limits>
struct P{double x,y,z;};
extern "C" double contact_gap(const double *bed,int n,double origin,double ds,const double *xyz,const int *tri,int nf){
 double gap=std::numeric_limits<double>::infinity();
 for(int it=0;it<nf;it++){
  P t[3];double x0=1e10,y0=1e10,x1=-1e10,y1=-1e10;
  for(int k=0;k<3;k++){const double *v=xyz+3*tri[3*it+k];t[k]={(v[0]-origin)/ds,(v[1]-origin)/ds,v[2]};x0=std::min(x0,t[k].x);x1=std::max(x1,t[k].x);y0=std::min(y0,t[k].y);y1=std::max(y1,t[k].y);}
  for(int i=std::max(0,(int)std::floor(x0));i<=std::min(n-2,(int)std::floor(x1));i++)
   for(int j=std::max(0,(int)std::floor(y0));j<=std::min(n-2,(int)std::floor(y1));j++)for(int upper=0;upper<2;upper++){
    P p[10],q[10];int count=3;for(int k=0;k<3;k++)p[k]={t[k].x-i,t[k].y-j,t[k].z};
    for(int edge=0;edge<3&&count;edge++){
     auto side=[&](P a){if(upper)return edge==0?a.x:edge==1?1-a.y:a.y-a.x;return edge==0?a.y:edge==1?1-a.x:a.x-a.y;};
     int m=0;P a=p[count-1];double sa=side(a);
     for(int k=0;k<count;k++){P b=p[k];double sb=side(b);
      if((sa<0)!=(sb<0)){double w=sa/(sa-sb);q[m++]={a.x+w*(b.x-a.x),a.y+w*(b.y-a.y),a.z+w*(b.z-a.z)};}
      if(sb>=0)q[m++]=b;a=b;sa=sb;
     }
     count=m;for(int k=0;k<count;k++)p[k]=q[k];
    }
    const double a=bed[i*n+j],b=bed[(i+1)*n+j],c=bed[(i+1)*n+j+1],d=bed[i*n+j+1];
    double gx=upper?c-d:b-a,gy=upper?d-a:c-b;
    for(int k=0;k<count;k++)gap=std::min(gap,p[k].z-(a+gx*p[k].x+gy*p[k].y));
   }
 }
 return gap;
}
