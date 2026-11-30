// Resident MAC primitives, compiled for the active CUDA device with NVRTC.
// A launch handles one physical wall. Consecutive walls stay ordered at corners.
extern "C" __global__ void wet_glass_faces(int n, const int *rows, int normal,
        int sx, int sy, int cells, const int *type, const double *fm, double *u,
        double marker_mass, double shear, double line, double *energy) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double wall_loss = 0., line_loss = 0.;
    if (j < n) {
        int id = rows[j];
        for (int a = 0; a < 3; ++a) {
            if (a == normal) continue;
            int prev = id - (a == 0 ? 1 : a == 1 ? sx : sy);
            int other = type[prev], here = type[id];
            bool wet = here >= 0 && other >= 0 && (here == 1 || other == 1);
            if (!wet) continue;
            int face = a*cells + id;
            double mass = fm[face]*marker_mass;
            if (mass <= 0.) continue;
            double before = u[face];
            double after = before*mass/(mass+shear);
            wall_loss += .5*mass*(before-after)*(before+after);
            if (a == 2 && here == 0 && other == 1) {
                before = after;
                after = before*mass/(mass+line);
                line_loss += .5*mass*(before-after)*(before+after);
            }
            u[face] = after;
        }
    }
    __shared__ double wall_sum[256], line_sum[256];
    int lane = threadIdx.x;
    wall_sum[lane] = wall_loss;
    line_sum[lane] = line_loss;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (lane < s) {
            wall_sum[lane] += wall_sum[lane+s];
            line_sum[lane] += line_sum[lane+s];
        }
        __syncthreads();
    }
    if (!lane) {
        atomicAdd(energy+6,wall_sum[0]);
        atomicAdd(energy+7,line_sum[0]);
    }
}
__device__ double distance_local(double x,double y,double z,const double*model,int blows){
 if(blows<0){
  // Cube-map of the measured material-space radius. Dominant axis sets the face.
  const double p[3]={x,y,z};
  int a=fabs(x)>=fabs(y)?0:1;
  if(fabs(z)>fabs(p[a])) a=2;
  double m=fabs(p[a]),r=sqrt(x*x+y*y+z*z);
  if(m<1e-14) return -model[0];
  int n=-blows,side=2*a+(p[a]>0);
  double u=fmin(n,fmax(0.,(.5*n)*(1.+p[(a+1)%3]/m)));
  double v=fmin(n,fmax(0.,(.5*n)*(1.+p[(a+2)%3]/m)));
  int i=min((int)u,n-1),j=min((int)v,n-1);
  const double* q=model+(side*(n+1)+i)*(n+1)+j;
  u-=i;v-=j;
  double front=(1.-u)*((1.-v)*q[0]+v*q[1])+u*((1.-v)*q[n+1]+v*q[n+2]);
  return (r-front)*m/r;
 }
 x+=model[0];y+=model[1];z+=model[2];
 z-=model[24]*x+model[25]*y;
 double dx=fabs(x)-.024,dy=fabs(y)-.024,dz=fabs(z)-.024;
 double v=sqrt(pow(fmax(dx,0.),2.0)+pow(fmax(dy,0.),2.0)+pow(fmax(dz,0.),2.0))+fmin(fmax(dx,fmax(dy,dz)),0.)-.001-.00016*sin(145*x+64*y+92*z)*cos(82*x-117*y+69*z);
 for(int j=0;j<3;j++){const double*b=model+12+j*4;v=fmax(v,b[0]*x+b[1]*y+b[2]*z-b[3]);}
 if(x>.012 && y<-.014 && z>.014)for(int j=0;j<blows;j++){
  const double*b=model+26+j*8;bool top=b[0]==0;
  double s=1000*x-b[1],t=1000*(top?y:z)-b[2],u=(b[3]*s+b[4]*t)/b[5],w=(-b[4]*s+b[3]*t)/b[6];
  if(fabs(u)>1.5||fabs(w)>1.5)continue;
  double floor=.89+.4*u-.15*w-.17*fabs(w+.31*u-.16)+.065*u*u+.028*sin(10*u+1.8*w)*exp(-2*(u+.30)*(u+.30));
  double shape=fmin(fmin(floor,3.4*(1+u-.14*w)),fmin(4.6*(1-.52*u*u-w*w-.20*u*w+.13*u),4.2*(1.12-u+.1*w)));
  if(shape>0){double yy=top?y:-.025,zz=top?.025:z;double relief=.00016*sin(145*x+64*yy+92*zz)*cos(82*x-117*yy+69*zz);
   v=fmax(v,(top?z:-y)-.025-relief+.001*b[7]*shape);}
 }
 return v;
}
extern "C" __global__ void sdf(const int n,const double* p,const double* model,const int blows,double* out){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)out[i]=distance_local(p[3*i],p[3*i+1],p[3*i+2],model,blows);
}
extern "C" __global__ void transfer_cuda(int n,int sx,int sy,int cells,double h,double half_x,const float* markers,
 double* u,double* m,int* counts,double* sample,int scatter,int* invalid){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double x[3]={(markers[6*i]+half_x)/h+2,(markers[6*i+1]+.095)/h+2,(markers[6*i+2]-.005)/h+2};
 if(!(x[0]>=.5 && x[0]<sx-1 && x[1]>=.5 && x[1]<sy-1 && x[2]>=.5 && x[2]<cells/(sx*sy)-1)){atomicMin(invalid,i);return;}
 if(scatter)atomicAdd(counts+int(floor(x[0]))+sx*(int(floor(x[1]))+sy*int(floor(x[2]))),1);
 for(int t=0;t<3;t++){
  int j[3];double f[3];for(int s=0;s<3;s++){double a=x[s]-(t==s?0.:.5);j[s]=(int)floor(a);f[s]=a-j[s];}
  int start=t*cells+j[0]+sx*(j[1]+sy*j[2]);double v=0,d=0;
  for(int z=0;z<2;z++)for(int y=0;y<2;y++)for(int k=0;k<2;k++){
   double w=(k?f[0]:1-f[0])*(y?f[1]:1-f[1])*(z?f[2]:1-f[2]);int id=start+k+sx*(y+sy*z);
   if(scatter){atomicAdd(u+id,w*markers[6*i+3+t]);atomicAdd(m+id,w);}
   else{v+=w*u[id];d+=w*(u[id]-m[id]);}
  }
  if(!scatter){sample[6*i+t]=v;sample[6*i+3+t]=d;}
 }
}
extern "C" __global__ void matvec(int n,const int* nbr,const double* off,const double* diag,const double* x,double* y){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double v=diag[i]*x[i];for(int j=0;j<6;j++){int k=nbr[n*j+i];if(k>=0)v-=off[n*j+i]*x[k];}y[i]=v;
}
extern "C" __global__ void wall_donors(int n,const int* ids,const int* types,int sx,int sy,int nz,int axis,int distance,int* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;int a=ids[i],s[3]={1,sx,sx*sy};int best=100000,donor=-1;
 int aa[3]={a%sx,(a/sx)%sy,a/(sx*sy)};int limit[3]={sx-2,sy-2,nz+2};
 for(int u=-distance;u<=distance;u++)for(int v=-distance;v<=distance;v++){int j1=(axis+1)%3,j2=(axis+2)%3;
  if(aa[j1]+u<2||aa[j2]+v<2||aa[j1]+u>=limit[j1]||aa[j2]+v>=limit[j2])continue;
  int d=u*u+v*v;if(d>=best||d>distance*distance)continue;
  int b=a+u*s[j1]+v*s[j2];if(types[b]==1){donor=b;best=d;}
 }
 out[i]=donor;
}
extern "C" __global__ void advect(int count,float* markers,const double* sample,const double* R,
 const double* c,const double* v,const double* omega,const double* model,int blows,double dt,double top,double half_x,
 unsigned char* escaped,double* partial,const int* occupancy,int sx,int sy,double h,int spray,int audit,double* changes){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double speed2=0,pic=0,ice=0,wall=0,escape=0;
 if(i<count){
  double x[3],u[3],arm[3],dist=0.;
  double resolved=1.;
  if(spray){
   int ix=(int)floor((markers[6*i]+half_x)/h)+2,iy=(int)floor((markers[6*i+1]+.095)/h)+2;
   int iz=(int)floor((markers[6*i+2]-.005)/h)+2;
   int a=ix+sx*(iy+sy*iz),s=sx*sy;
   int support=occupancy[a]+occupancy[a-1]+occupancy[a+1]+occupancy[a-sx]+occupancy[a+sx]+occupancy[a-s]+occupancy[a+s];
   // One full cell contains eight markers. Isolated spray carries its own momentum
   // under gravity until its MAC stencil again contains a resolved liquid volume.
   resolved=fmin(1.,fmax(0.,(support-8.)/12.));resolved*=resolved*(3.-2.*resolved);
  }
  for(int t=0;t<3;t++){
   double gravity=(t==2?-9.81:0.), prior=markers[6*i+t+3];
   x[t]=markers[6*i+t]+dt*(resolved*sample[6*i+t]+(1-resolved)*(prior+.5*dt*gravity));
   double flip=.97*(prior+sample[6*i+3+t])+.03*sample[6*i+t];
   u[t]=resolved*flip+(1-resolved)*(prior+dt*gravity);
   if(audit){double full=resolved*(prior+sample[6*i+3+t])+(1.-resolved)*(prior+dt*gravity);
    pic+=.5*(full*full-u[t]*u[t]);ice+=.5*u[t]*u[t];}
   arm[t]=x[t]-c[t];dist+=arm[t]*arm[t];
  }
  if(dist<.002){
   double p[3]={};for(int t=0;t<3;t++)for(int k=0;k<3;k++)p[t]+=R[3*k+t]*arm[k];
   double phi=distance_local(p[0],p[1],p[2],model,blows);
   if(phi<0){
    double g[3],norm2=0;
    for(int t=0;t<3;t++){
     double a=p[t];p[t]=a+1e-6;double plus=distance_local(p[0],p[1],p[2],model,blows);
     p[t]=a-1e-6;g[t]=plus-distance_local(p[0],p[1],p[2],model,blows);
     p[t]=a;norm2+=g[t]*g[t];
    }
    double normal[3]={},vn=0;
    for(int t=0;t<3;t++){
     for(int k=0;k<3;k++)normal[t]+=R[3*t+k]*g[k]/fmax(sqrt(norm2),1e-12);
     x[t]-=phi*normal[t];arm[t]=x[t]-c[t];
    }
    for(int t=0;t<3;t++){
     int a=(t+1)%3,b=(t+2)%3;vn+=(u[t]-v[t]-omega[a]*arm[b]+omega[b]*arm[a])*normal[t];
    }
    for(int t=0;t<3;t++)u[t]-=fmin(0.,vn)*normal[t];
   }
  }
  if(audit)for(int t=0;t<3;t++){ice-=.5*u[t]*u[t];wall+=.5*u[t]*u[t];}
  bool out=((fabs(x[0])>=half_x||fabs(x[1])>=.095)&&x[2]>.20)||x[2]>top;
  escaped[i]=out;
  for(int t=0;t<2;t++)if(fabs(x[t])>=(t==0?half_x:.095)){x[t]=copysign((t==0?half_x:.095)-1e-7,x[t]);u[t]=0;}
  if(x[2]<.005){x[2]=.0050001;u[2]=fmax(0.,u[2]);}
  for(int t=0;t<3;t++){
   if(audit){wall-=.5*u[t]*u[t];if(out)escape+=.5*u[t]*u[t];}
   markers[6*i+t]=x[t];markers[6*i+t+3]=u[t];if(!out)speed2+=u[t]*u[t];
  }
 }
 __shared__ double values[256];values[threadIdx.x]=speed2;__syncthreads();
 for(int stride=128;stride;stride/=2){if(threadIdx.x<stride)values[threadIdx.x]=fmax(values[threadIdx.x],values[threadIdx.x+stride]);__syncthreads();}
 if(!threadIdx.x)partial[blockIdx.x]=values[0];
 if(audit){
  if(i<count && escaped[i])escape+=9.81*(markers[6*i+2]-.005);
  double terms[4]={pic,ice,wall,escape};
  for(int t=0;t<4;t++){
   __syncthreads();values[threadIdx.x]=terms[t];__syncthreads();
   for(int stride=128;stride;stride/=2){if(threadIdx.x<stride)values[threadIdx.x]+=values[threadIdx.x+stride];__syncthreads();}
   if(!threadIdx.x)changes[4*blockIdx.x+t]=values[0];
  }
 }
}
