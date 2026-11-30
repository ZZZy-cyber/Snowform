// Physical node membership for split-field assembly; no particle pairs are stored.
__global__ void stencil_ids_gpu_kernel(int n,GridSpec g,const double*x,int*ids){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    Shape sh(rd(x+3*p),g);
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++)
        ids[27LL*p+9*a+3*b+c]=sh.valid&&sh.value(a,b,c)>1e-25?sh.id(a,b,c,g):-1;
}
extern "C" int stencil_ids_gpu(int n,GridSpec g,const double*x,int*ids){
    LAUNCH(n,stencil_ids_gpu_kernel,g,x,ids);
}
__global__ void outside_kernel(int n,const int*ids,const unsigned char*inside,const unsigned char*flag,int*hit){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n||inside[p])return;
    for(int k=0;k<27;k++){int node=ids[27LL*p+k];if(node>=0&&flag[node]){hit[p]=1;return;}}
}
extern "C" int outside_gpu(int n,const int*ids,const unsigned char*inside,const unsigned char*flag,int*hit){
    LAUNCH(n,outside_kernel,ids,inside,flag,hit);
}

