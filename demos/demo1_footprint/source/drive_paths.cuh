// Factor the same quadrature into paths i->k->j. Reference and surviving path
// weights are summed in temporary storage belonging to one receiver block.
__global__ void drive_paths_kernel(int n,Columns q,const int* ids,const double*eq,const double*H,
                                   double*result,int bx,int by,int bz,int Kz,int Ky,int Kx){
    int u=blockIdx.x;if(u>=n)return;int i=ids?ids[u]:u,t=threadIdx.x;
    if(absent(i)){if(t==0)result[u]=0.;return;}
    int cx=i/q.nz/q.ny,cy=(i/q.nz)%q.ny;
    int Y=2*by+1,Z=2*bz+1,B=(2*bx+1)*Y*Z;
    V xi=q.pos(i);
    extern __shared__ double scratch[];
    double* ref=scratch;double* alive=scratch+B;
    for(int j=t;j<B;j+=blockDim.x)ref[j]=alive[j]=0;
    __syncthreads();
    int yz=(2*Ky+1)*(2*Kz+1);
    for(int m=t;m<(2*Kx+1)*yz;m+=blockDim.x){
        int xx=cx+m/yz-Kx,yy=cy+(m/(2*Kz+1))%(2*Ky+1)-Ky;
        if(xx<0||yy<0||xx>=q.nx||yy>=q.ny)continue;
        int col=xx*q.ny+yy,zz=int(floor(xi.z/q.dz[col]-.5))+m%(2*Kz+1)-Kz;
        if(zz<0||zz>=q.nz)continue;int k=col*q.nz+zz;V xk=q.pos(k);
        double a;double first=q.link(i,k,xi,xk,a)*q.vol[col];if(first<=0)continue;
        ball(q,k,xk,.003,[&](int j,V xj,double){
            V v=xj-xi;if(dot(v,v)>=.005*.005)return;
            int jc=j/q.nz;int js=j%q.nz-int(floor(xi.z/q.dz[jc]-.5))+bz;
            int s=((jc/q.ny-cx+bx)*Y+(jc%q.ny-cy+by))*Z+js;
            double b;double second=q.link(k,j,xk,xj,b);double path=first*second;
            if(path>0){atomicAdd(ref+s,path);atomicAdd(alive+s,path*a*b);}
        });
    }
    __syncthreads();
    double total=0,change=0;
    for(int s=t;s<B;s+=blockDim.x){
        if(ref[s]<=0)continue;
        int jc=(cx+s/(Y*Z)-bx)*q.ny+cy+(s/Z)%Y-by;
        int j=jc*q.nz+int(floor(xi.z/q.dz[jc]-.5))+s%Z-bz;
        if((q.component&&q.component[i]!=q.component[j])||q.cut(i,j,q.occluded,q.no))continue;
        V diff=q.pos(j)-xi;double w=1.-dot(diff,diff)/(.005*.005);
        w=w*w*q.vol[jc]*fmin(1.,alive[s]/ref[s]);double g=1.-H[16LL*j+14];
        total+=w;change+=w*g*g*(eq[j]-eq[i]);
    }
    __syncthreads();
    scratch[t]=total;scratch[blockDim.x+t]=change;__syncthreads();
    for(int z=blockDim.x/2;z;z/=2){
        if(t<z){scratch[t]+=scratch[t+z];scratch[t+blockDim.x]+=scratch[t+blockDim.x+z];}
        __syncthreads();
    }
    if(t==0)result[u]=scratch[0]>0?fmax(0.,eq[i]+scratch[blockDim.x]/scratch[0]):NAN;
}
extern "C" int drive_paths_gpu(int n,Columns q,const int*ids,const double*eq,const double*H,double*out,double dzmin){
    int bx=int(ceil(.005/q.hx))+1,by=int(ceil(.005/q.hy))+1,bz=int(ceil(.005/dzmin))+1;
    int kx=int(ceil(.003/q.hx))+1,ky=int(ceil(.003/q.hy))+1,kz=int(ceil(.003/dzmin))+1;
    int bytes=16*(2*bx+1)*(2*by+1)*(2*bz+1);
    if(bytes>47000)return drive_tile_gpu(n,q,ids,eq,H,out,dzmin);
    drive_paths_kernel<<<n,128,bytes>>>(n,q,ids,eq,H,out,bx,by,bz,kz,ky,kx);
    return cudaGetLastError();
}

