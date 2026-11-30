// An exclusion requires a witnessed larger history in a direction used by the native crest test.
// Ambiguous roundoff or a missing witness is delegated to the native test, including all eigensolves.
__global__ void ridge_screen_kernel(int n,Columns q,const double*F,const double*H,const double*normal,
                                    unsigned char*known,double*locked,unsigned char*eligible){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    eligible[p]=0;if(H[16LL*p+14]<1.-8.*2.2204460492503131e-16)return;
    if(!known[p]){
        V world=rd(normal+3LL*p);const double*f=F+9LL*p;
        V ref={dot(col(f,0),world),dot(col(f,1),world),dot(col(f,2),world)};
        ref=ref*(1./fmax(norm(ref),1.e-30));wr(locked+3LL*p,ref);known[p]=1;
    }
    V N=rd(locked+3LL*p);if(norm(mv(F+9LL*p,N))<1.-1.e-12)return;
    V center=q.pos(p);double history=H[16LL*p+13];bool excluded=false;
    ball(q,p,center,.005,[&](int j,V other,double d2){
        if(excluded||p==j||d2<1.e-24)return;
        double dh=H[16LL*j+13]-history;
        if(dh>fmax(1.e-12,fabs(history)*1.e-8)+1.e-14 && fabs(dot(other-center,N))>(.82+1.e-12)*sqrt(d2))
            excluded=true;
    });
    eligible[p]=!excluded;
}
extern "C" int ridge_screen_gpu(int n,Columns q,const double*F,const double*H,const double*normal,
                                unsigned char*known,double*locked,unsigned char*eligible){
    LAUNCH(n,ridge_screen_kernel,q,F,H,normal,known,locked,eligible);
}

