// One material receiver per block. Only its current direct support lives in shared memory.
struct Hop {V X;double w,live;int id;};
__global__ void drive_tile_kernel(int n, Columns q,const int* ids,const double* eq,const double* H,
                                  double*out,int bx,int by,int bz){
    int row=blockIdx.x;if(row>=n)return;int i=ids?ids[row]:row,t=threadIdx.x;
    if(absent(i)){if(t==0)out[row]=0.;return;}
    extern __shared__ Hop hop[];
    __shared__ int count;
    __shared__ double sums[128],diffs[128];
    int ic=i/q.nz,ix=ic/q.ny,iy=ic%q.ny;V xi=q.pos(i);
    if(t==0){
        int num=0;
        ball(q,i,xi,.003,[&](int k,V xk,double){double live;double w=q.link(i,k,xi,xk,live)*q.vol[k/q.nz];
            if(w>0)hop[num++]={xk,w,w*live,k};});
        count=num;
    }
    __syncthreads();
    double total=0,change=0;
    int sY=2*by+1,sZ=2*bz+1;
    for(int u=t;u<(2*bx+1)*sY*sZ;u+=blockDim.x){
        int cx=ix+u/(sY*sZ)-bx,cy=iy+(u/sZ)%sY-by;
        if(cx<0||cx>=q.nx||cy<0||cy>=q.ny)continue;
        int col=cx*q.ny+cy;
        int z=(int)floor(xi.z/q.dz[col]-.5)+u%sZ-bz;
        if(z<0||z>=q.nz)continue;int j=col*q.nz+z;
        V xj=q.pos(j),dj=xj-xi;double d2=dot(dj,dj);
        if(d2>=.005*.005||(q.component&&q.component[i]!=q.component[j])||q.cut(i,j,q.occluded,q.no))continue;
        double ref=0,live=0;
        for(int k=0;k<count;k++){
            Hop v=hop[k];double tail;
            double w=q.link(v.id,j,v.X,xj,tail);
            ref+=w*v.w;live+=w*v.live*tail;
        }
        if(ref<=0)continue;
        double w=1.-d2/(.005*.005);w=w*w*q.vol[col]*fmin(1.,live/ref);
        double s=1.-H[16LL*j+14];
        total+=w;change+=w*s*s*(eq[j]-eq[i]);
    }
    sums[t]=total;diffs[t]=change;__syncthreads();
    for(int stride=64;stride;stride/=2){
        if(t<stride){sums[t]+=sums[t+stride];diffs[t]+=diffs[t+stride];}
        __syncthreads();
    }
    if(!t)out[row]=sums[0]>0?fmax(0.,eq[i]+diffs[0]/sums[0]):NAN;
}
extern "C" int drive_tile_gpu(int n,Columns q,const int*ids,const double*eq,const double*H,double*out,double dzmin){
    int bx=int(ceil(.005/q.hx))+1,by=int(ceil(.005/q.hy))+1,bz=int(ceil(.005/dzmin))+1;
    int nxy=(2*int(ceil(.003/q.hx))+3)*(2*int(ceil(.003/q.hy))+3);
    int cap=nxy*(2*int(ceil(.003/dzmin))+3);
    int size=int(sizeof(Hop))*cap;
    if(size+2304>46080) return drive_gpu(n,q,ids,eq,H,out);
    drive_tile_kernel<<<n,128,size>>>(n,q,ids,eq,H,out,bx,by,bz);
    return cudaGetLastError();
}

