// Bounded receiver cache. Each entry stores one reference quadrature coefficient
// and a relative column offset. No material states, topology or endpoint graph
// live here. Uncached rows still evaluate all the same paths on demand.
__global__ void candidate_upper(int n,Columns q,const double* eq,const double* H,unsigned char* active){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(absent(i)){active[i]=0;return;}
    if(eq[i]>H[16LL*i+13]){active[i]=1;return;}
    bool grow=false;
    ball(q,i,q.pos(i),.005,[&](int j,V,double){grow|=eq[j]>H[16LL*i+13];});
    active[i]=grow;
}
extern "C" int upper_gpu(int n,Columns q,const double* eq,const double* H,unsigned char* active){
    LAUNCH(n,candidate_upper,q,eq,H,active);
}
__global__ void count_terms(int n,Columns q,const int* receiver,int* nnz){
    int s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=n)return;
    int i=receiver[s],num=0;if(absent(i)){nnz[s]=0;return;}ball(q,i,q.pos(i),.005,[&](int,V,double){num++;});nnz[s]=num;
}
extern "C" int count_terms_gpu(int n,Columns q,const int* r,int* cnt){LAUNCH(n,count_terms,q,r,cnt);}
__global__ void cache_terms(int n,Columns q,const int* receivers,const int64_t* splits,double* weight,int* offset){
    int s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=n)return;int i=receivers[s];V x=q.pos(i);int64_t widx=splits[s];
    if(absent(i))return;
    double sum=0;
    ball(q,i,x,.005,[&](int j,V xj,double d2){
        double ref=0,alive=0;
        ball(q,i,x,.003,[&](int k,V xk,double){
            double a,b;double wik=q.link(i,k,x,xk,a);if(!wik)return;
            double w=wik*q.vol[k/q.nz]*q.link(k,j,xk,xj,b);ref+=w;alive+=w*a*b;
        });
        double eta=1.-d2/(.005*.005);
        double v=(ref>0&&!q.cut(i,j,q.occluded,q.no)&&(!q.component||q.component[i]==q.component[j]))?
               eta*eta*q.vol[j/q.nz]*fmin(1.,alive/ref):0;
        weight[widx]=v;offset[widx]=j-i;widx++;sum+=v;
    });
    for(int64_t z=splits[s];z<widx;++z)weight[z]/=sum;
}
extern "C" int cache_terms_gpu(int n,Columns q,const int* r,const int64_t* splits,double* weight,int* offset){
    LAUNCH(n,cache_terms,q,r,splits,weight,offset);
}
__global__ void apply_terms(int n,const int*receivers,const int64_t* splits,const double* weight,const int* offset,
                            const double* local,const double* H,const unsigned char*active,double* result){
    int s=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(s>=n)return;
    int i=receivers[s];if(!active[i])return;double change=0;
    for(int64_t z=splits[s]+l;z<splits[s+1];z+=32){
        int j=i+offset[z];double g=1.-H[16LL*j+14];
        change+=weight[z]*g*g*(local[j]-local[i]);
    }
    for(int shift=16;shift;shift/=2)change+=__shfl_down_sync(0xffffffff,change,shift);
    if(!l)result[i]=fmax(0.,local[i]+change);
}
extern "C" int apply_terms_gpu(int n,const int* r,const int64_t* splits,const double* weight,const int* offset,
                               const double* local,const double* H,const unsigned char* active,double* result){
    apply_terms<<<(n+3)/4,128>>>(n,r,splits,weight,offset,local,H,active,result);return cudaGetLastError();
}

