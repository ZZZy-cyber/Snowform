// Compute cache-facing properties on the device once per exposure. Keep the
// particle state and the live snow bed on their device pages between exports.
enum Column { Pos, Vel=3, Radius=6, Mass, Rho, Alpha, Launch, LastHit, AirRho,
              GearHit, AbrWork, AbrTime, AbrEnergy, DoubleColumns };
enum Label { Source, State, Links, Hit, IntColumns };
struct Snapshot {
    Buffer<double> values,bed;
    Buffer<int> labels;
    Buffer<unsigned char> flags;
    int step=-1;
};
template<class T> inline void download(T* dst,const T* src,size_t n){
    if(!n)return;
#ifdef __CUDACC__
    checked(cudaMemcpy(dst,src,n*sizeof(T),cudaMemcpyDefault));
#else
    std::copy(src,src+n,dst);
#endif
}
HD void cacheParticle(const Engine& e,double* f,int* ints,unsigned char* flags,int i,int n){
    const Point& p=e.particles[i];
    f[3*i]=e.x[i].x;f[3*i+1]=e.x[i].y;f[3*i+2]=e.x[i].z;
    f[Vel*n+3*i]=e.v[i].x;f[Vel*n+3*i+1]=e.v[i].y;f[Vel*n+3*i+2]=e.v[i].z;
    f[Radius*n+i]=p.links>0?maximum(p.airR,.60*e.h):p.airR;
    f[Mass*n+i]=e.m[i];f[Rho*n+i]=p.density;f[Alpha*n+i]=p.alpha;
    f[Launch*n+i]=p.launch;f[LastHit*n+i]=p.lastHit;f[GearHit*n+i]=p.gearHit;
    f[AirRho*n+i]=p.links>0?maximum(170.,p.density):((p.fractureFine||p.abraded)?520.:clip(190.+95.*std::log(1.+p.airR/.001),190.,470.));
    f[AbrWork*n+i]=p.abrasionWork;f[AbrTime*n+i]=p.abrasionTime;f[AbrEnergy*n+i]=p.abrasionKinetic;
    ints[i]=p.source;ints[State*n+i]=p.state;ints[Links*n+i]=p.links;ints[Hit*n+i]=p.directlyHit;
    flags[i]=p.fractureFine;flags[n+i]=p.abraded;
}
HD void cacheBed(const Engine& e,double* out,int i,int n){
    out[i]=e.supportSink(i);out[n+i]=Engine::supportRho*std::exp(e.supportAlpha[i]);
    int layer=e.excavated[i];
    double x=e.x0+(i%e.nx)*e.h,y=e.y0+(i/e.nx)*e.h;
    double texture=.5+.24*std::sin(16*x+7*y+6*(layer+.5)*e.dz)+.20*std::sin(10*y-4*x);
    double rho=layer>=8?242.+25*texture:93.+25*texture+2*layer;
    if(layer>=e.layers)rho=out[n+i];
    out[2*n+i]=e.depositVolume[i]>1.e-10?e.depositMass[i]/e.depositVolume[i]:rho;
}
#ifdef __CUDACC__
__global__ void particlesToCache(const Engine* e,double* f,int* ints,unsigned char* flags,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)cacheParticle(*e,f,ints,flags,i,n);
}
__global__ void bedToCache(const Engine* e,double* out,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)cacheBed(*e,out,i,n);
}
#endif
