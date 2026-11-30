#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
using V=std::array<double,3>;
static V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
static V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
static double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Node {V low,high;int a,b,lo,hi;};
struct Tree{
 const double *v;const int *t;std::vector<int> index;std::vector<Node> nodes;std::vector<V> center;
 V vertex(int i) const {return {v[3*i],v[3*i+1],v[3*i+2]};}
 Tree(const double *p,const int *f,int n):v(p),t(f),index(n),center(n){
  for(int i=0;i<n;++i){index[i]=i;for(int k=0;k<3;++k)center[i][k]=(v[t[3*i]*3+k]+v[t[3*i+1]*3+k]+v[t[3*i+2]*3+k])/3.;}
  nodes.reserve(n/3+1);if(n)build(0,n);
 }
 int build(int lo,int hi){
  Node q{{1e10,1e10,1e10},{-1e10,-1e10,-1e10},-1,-1,lo,hi};
  for(int i=lo;i<hi;++i){const int face=index[i];for(int j=0;j<3;++j){auto p=vertex(t[3*face+j]);for(int k=0;k<3;++k){q.low[k]=std::min(q.low[k],p[k]);q.high[k]=std::max(q.high[k],p[k]);}}}
  int id=nodes.size();nodes.push_back(q);
  if(hi-lo>8){auto ext=sub(q.high,q.low);int ax=std::max_element(ext.begin(),ext.end())-ext.begin();int m=(lo+hi)/2;std::nth_element(index.begin()+lo,index.begin()+m,index.begin()+hi,[&](int a,int b){return center[a][ax]<center[b][ax];});int a=build(lo,m),b=build(m,hi);nodes[id].a=a;nodes[id].b=b;}
  return id;
 }
 void hit(int id,V o,V d,double &best,int &winner){
  const auto &q=nodes[id];double mn=0,mx=best;
  for(int k=0;k<3;++k){
   if(std::abs(d[k])<1e-16){if(o[k]<q.low[k]-1e-15||o[k]>q.high[k]+1e-15)return;continue;}
   double a=(q.low[k]-o[k])/d[k],b=(q.high[k]-o[k])/d[k];if(a>b)std::swap(a,b);mn=std::max(mn,a);mx=std::min(mx,b);if(mn>mx+1e-15)return;
  }
  if(q.a>=0){hit(q.a,o,d,best,winner);hit(q.b,o,d,best,winner);return;}
  for(int i=q.lo;i<q.hi;++i){int f=index[i];V a=vertex(t[3*f]),e1=sub(vertex(t[3*f+1]),a),e2=sub(vertex(t[3*f+2]),a),p=cross(d,e2);double det=dot(e1,p);if(std::abs(det)<1.e-29)continue;
   V s=sub(o,a);double u=dot(s,p)/det;if(u< -1e-9||u>1+1e-9)continue;V r=cross(s,e1);double vv=dot(d,r)/det;if(vv< -1e-9||u+vv>1+1e-9)continue;double depth=dot(e2,r)/det;
   if(depth>1e-12&&depth<best){best=depth;winner=f;}}
 }
};
extern "C" void* make_tree(const double *v,const int *t,int n){return new Tree(v,t,n);}
extern "C" void free_tree(void *p){delete static_cast<Tree*>(p);}
extern "C" int ray_hit(void *p,const double *s,const double *d,double *length){auto &t=*static_cast<Tree*>(p);int i=-1;if(!t.nodes.empty())t.hit(0,{s[0],s[1],s[2]},{d[0],d[1],d[2]},*length,i);return i;}
