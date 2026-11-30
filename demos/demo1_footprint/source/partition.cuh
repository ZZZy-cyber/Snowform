// Reclassify only geometric nodes whose support or material graph changed. Each
// accepted node uses the same induced reference graphs as snow28_partition.
__global__ void bins_kernel(int n, GridSpec g,const double*x,int* base,unsigned* signature,
       const unsigned char*changed,int* dirty){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    if(absent(p)){base[p]=0;signature[p]=0;return;}
    Shape sh(rd(x+3LL*p),g);int cell=sh.id(0,0,0,g);unsigned mask=0;
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++)
        if(sh.value(a,b,c)>1e-25)mask|=1u<<(9*a+3*b+c);
    int old=base[p];unsigned prev=signature[p];base[p]=cell;signature[p]=mask;
    if(old==cell&&prev==mask&&(!changed||!changed[p]))return;
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        unsigned bit=1u<<(9*a+3*b+c);
        if(old==cell && !(((prev^mask) | ((changed&&changed[p])?mask:0u))&bit))continue;
        int delta=(a*g.dim[1]+b)*g.dim[2]+c;
        atomicExch(dirty+cell+delta,1);if(old>=0)atomicExch(dirty+old+delta,1);
    }
}
__device__ int leader(int* parent,int a){while(parent[a]!=a)a=parent[a];return a;}
__device__ void join_sets(int*parent,int a,int b){while(true){
    a=leader(parent,a);b=leader(parent,b);if(a==b)return;
    int high=max(a,b),low=min(a,b);if(atomicCAS(parent+high,high,low)==high)return;
}}
__global__ void partition_kernel(int n,GridSpec g,Columns q,double hp,const int*dirtynodes,
    const int*ptr,const int*order,const unsigned*sig,const long long*pcut,int ncut,
    const unsigned char* near,const int*pcomp,unsigned short*rank,int*extra,int*overflow){
    constexpr int cap=512;
    int u=blockIdx.x,t=threadIdx.x;if(u>=n)return;
    int node=dirtynodes[u],ix=node/(g.dim[1]*g.dim[2]),iy=(node/g.dim[2])%g.dim[1],iz=node%g.dim[2];
    __shared__ int id[cap],off[cap],pa[cap],pb[cap],key[cap],num,hot;
    __shared__ V ref[cap]; if(t==0){num=0;hot=0;}__syncthreads();
    if(t<27){int a=t/9,b=(t/3)%3,c=t%3;
        if(ix>=a&&iy>=b&&iz>=c){
            int cell=node-(a*g.dim[1]+b)*g.dim[2]-c;
            for(int e=ptr[cell];e<ptr[cell+1];e++){int p=order[e];if(!(sig[p]&(1u<<t)))continue;
                int s=atomicAdd(&num,1);if(s<cap){id[s]=p;off[s]=t;pa[s]=pb[s]=s;ref[s]=q.pos(p);
                    if(near&&near[p])atomicExch(&hot,1);}}
        }}
    __syncthreads();
    if(num>cap){if(t==0){overflow[u]=1;extra[node]=0;}return;}
    if(!num){if(!t)extra[node]=0;return;}
    for(int s=t;s<num;s+=blockDim.x){int a=id[s];
        for(int j=0;j<s;j++){int b=id[j];V v=ref[s]-ref[j];double r2=dot(v,v);
            if(r2<.003*.003){
                double xy=v.x*v.x+v.y*v.y;
                if(fmin(q.roof[a/q.nz]-ref[s].z,q.roof[b/q.nz]-ref[j].z)>q.curvature*xy/8 &&
                   !q.cut(a,b,q.broken,q.nb))join_sets(pa,s,j);
            }
            if(hot&&r2<=1.81*hp*1.81*hp&&!q.cut(a,b,pcut,ncut))join_sets(pb,s,j);
        }}
    __syncthreads();
    // A local intersection of the finite support and parent partitions.
    for(int s=t;s<num;s+=blockDim.x){
        int f=leader(pa,s),p=hot?leader(pb,s):(pcomp?pcomp[id[s]]:0);
        int first=s;
        for(int j=0;j<s;j++)
            if(leader(pa,j)==f&&(hot?leader(pb,j):(pcomp?pcomp[id[j]]:0))==p){first=j;break;}
        key[s]=first;
    }
    __syncthreads();
    for(int s=t;s<num;s+=blockDim.x){
        int r=0;for(int j=0;j<key[s];j++)r+=key[j]==j;rank[27LL*id[s]+off[s]]=r;
    }
    if(!t){int count=0;for(int j=0;j<num;j++)count+=key[j]==j;extra[node]=count-1;}
}
__global__ void write_slots(int n,GridSpec g,const int*base,const unsigned*sig,const unsigned short*rank,
                 const int*offset,const int*extra,int*slot,unsigned char*hot){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;bool h=false;
    int nn=g.dim[0]*g.dim[1]*g.dim[2];
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        int s=9*a+3*b+c,node=base[p]+(a*g.dim[1]+b)*g.dim[2]+c;
        int r=rank[27LL*p+s];bool valid=sig[p]&(1u<<s);
        slot[27LL*p+s]=valid?(r?nn+offset[node]+r-1:node):-1;h|=valid&&extra[node]>0;
    }hot[p]=h;
}
extern "C" int bins_gpu(int n,GridSpec g,const double*x,int*base,unsigned*sig,const unsigned char*changed,int*dirty){
    LAUNCH(n,bins_kernel,g,x,base,sig,changed,dirty);
}
extern "C" int partition_gpu(int n,GridSpec g,Columns q,double hp,const int*dirty,const int*ptr,const int*order,
    const unsigned*sig,const long long*cut,int nc,const unsigned char*near,const int*pcomp,unsigned short*rank,int*extra,int*over){
    partition_kernel<<<n,128>>>(n,g,q,hp,dirty,ptr,order,sig,cut,nc,near,pcomp,rank,extra,over);return cudaGetLastError();
}
extern "C" int write_slots_gpu(int n,GridSpec g,const int*base,const unsigned*sig,const unsigned short*rank,
    const int*offset,const int*extra,int*slot,unsigned char*hot){LAUNCH(n,write_slots,g,base,sig,rank,offset,extra,slot,hot);}

