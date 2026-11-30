// Return the first surface along each view-factor direction, including occlusion by ice and snow.
#include "../thermal/rays.cpp"
extern "C" void first_surfaces(World* w,const double* top,const double* bottom,const double* normals,
                               int count,const double* dirs,int nd,int* face) {
 for(int k=0;k<nd;++k) for(int i=0;i<count;i+=4) {
   HitPacket hit{}; alignas(16) int valid[4];
   for(int j=0;j<4;++j) {
     int node=std::min(i+j,count-1);auto d=dirs+3*k;auto n=normals+3*node;
     auto q=(n[0]*d[0]+n[1]*d[1]+n[2]*d[2]>=0?top:bottom)+3*node;
     auto& r=hit.ray; valid[j]=i+j<count?-1:0;
     r.x[j]=q[0]*1000.;r.y[j]=q[1]*1000.;r.z[j]=q[2]*1000.;
     r.dx[j]=d[0];r.dy[j]=d[1];r.dz[j]=d[2];r.near[j]=0.00015f;
     r.far[j]=1.e8f;r.mask[j]=~0u;hit.geometry[j]=~0u;hit.primitive[j]=~0u;
   }
   rtcIntersect4(valid,w->scene,&hit,nullptr);
   for(int j=0;j<4&&i+j<count;++j)
     face[(i+j)*nd+k]=hit.geometry[j]==0?int(hit.primitive[j]):-1;
 }
}
