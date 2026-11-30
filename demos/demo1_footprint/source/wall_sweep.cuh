// Constraint stencils and inverse nodal masses stay fixed during the contact projection sweeps.
__global__ void wall_stencil_kernel(int n,GridSpec g,const double*x,const int*slots,const Row*r,
                                    const double*grid,int*ids,double*coeff,double*inverse_mass_coeff){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    Shape sh(rd(x+3LL*r[i].p),g);
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        int s=9*a+3*b+c;long long idx=27LL*i+s;double w=sh.value(a,b,c);
        ids[idx]=-1;coeff[idx]=inverse_mass_coeff[idx]=0;
        if(w<=1.e-25)continue;
        int j=slots?slots[27LL*r[i].p+s]:sh.id(a,b,c,g);
        double z=w+dot(sh.grad(a,b,c,g.h),r[i].off);
        ids[idx]=j;coeff[idx]=z;inverse_mass_coeff[idx]=z/grid[10LL*j];
    }
}
__global__ void wall_sweep_kernel(int n,double dt,double mu,const int*cells,const int*ptr,const int*order,
                                 const int*id,const double*coeff,const double*factor,Row*rows,double*grid,double*work){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;int cell=cells[i];
    for(int idx=ptr[cell];idx<ptr[cell+1];++idx){
        int rnum=order[idx];Row&r=rows[rnum];V rel=r.carrier;long long row=27LL*rnum;
        for(int s=0;s<27;++s){int j=id[row+s];if(j>=0)rel+=rd(grid+10LL*j+1)*coeff[row+s];}
        double vn=dot(rel,r.normal),limit=r.gap<0?-.08*r.gap/dt:-r.gap/dt;
        double jn=fmax(0.,r.jn+(limit-vn)/r.inv);V jt=r.jt-(rel-r.normal*vn)*(1/r.inv);
        double len=norm(jt),cap=jn*(r.kind==1?.18:mu);if(len>cap)jt=jt*(cap/len);
        V J=r.normal*(jn-r.jn)+jt-r.jt;r.jn=jn;r.jt=jt;if(dot(J,J)==0.)continue;
        atomicAdd(work+2*(r.kind-1),dot(rel-r.carrier,J)+.5*r.inv*dot(J,J));
        atomicAdd(work+2*(r.kind-1)+1,dot(r.carrier,J));
        for(int s=0;s<27;++s){double w=factor[row+s];if(w!=0){
            double*node=grid+10LL*id[row+s]+1;wr(node,rd(node)+J*w);
        }}
    }
}
extern "C" int wall_stencil_gpu(int n,GridSpec g,const double*x,const int*slots,const Row*r,
                                const double*grid,int*ids,double*coeff,double*inv){
    LAUNCH(n,wall_stencil_kernel,g,x,slots,r,grid,ids,coeff,inv);
}
extern "C" int wall_sweep_gpu(int sweeps,const int*offsets,double dt,double mu,
                              const int*cells,const int*ptr,const int*order,const int*id,
                              const double*coeff,const double*inv,Row*r,double*grid,double*work){
    for(int it=0;it<sweeps;++it)for(int c=0;c<27;++c){
        int n=offsets[c+1]-offsets[c];if(n)wall_sweep_kernel<<<(n+127)/128,128>>>(n,dt,mu,cells+offsets[c],ptr,order,id,coeff,inv,r,grid,work);
    }
    return cudaGetLastError();
}

