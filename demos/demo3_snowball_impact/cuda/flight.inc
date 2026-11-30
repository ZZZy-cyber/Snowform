KERNEL void flight(S s,const V* ref,V start,V velocity,V spin,double t){
 INDEX(i,s.n);double omega=mag(spin);V axis=omega>0?spin*(1./omega):V{};
 V r=ref[i]*cos(omega*t)+cross(axis,ref[i])*sin(omega*t)+axis*(dot(axis,ref[i])*(1-cos(omega*t)));
 V g={0,0,-s.q[10]};s.x[i]=r+start+velocity*t+g*(.5*t*t);
 s.v[i]=velocity+g*t+cross(spin,r);s.w[i]=spin;
}
KERNEL void normals(S s){INDEX(e,s.nb);B& b=s.bonds[e];V d=s.x[b.b]-s.x[b.a];b.normal=d*(1./mag(d));}
extern "C" int sf_flight(S* state,V* ref,V start,V velocity,V spin,double t){
 S s=*state;
#ifdef __CUDACC__
 if(!stream){cudaError_t err=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);if(err)return err;}
#endif
 RUN(flight,s.n,ref,start,velocity,spin,t);if(s.nb){RUN(normals,s.nb);}
#ifdef __CUDACC__
 return cudaStreamSynchronize(stream);
#else
 return 0;
#endif
}

