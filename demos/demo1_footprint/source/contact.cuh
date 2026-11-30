// Generate the same per-carrier ground/SDF constraints as sf28_push.
// Solve in 27 disjoint stencil colors, with serial rows inside each occupied base cell.
struct Row {
    int p,kind,key; double gap,inv,jn; V off,normal,carrier,jt,point;
};
struct BodyPose { V center,velocity,omega; double rot[9]; };
__device__ void make_row(int p,int kind,GridSpec g,Shape& sh,const int*slots,const double*grid,
        V off,V normal,V carrier,V pt,double gap,Row* rows,int*count){
    Row r{};r.p=p;r.kind=kind;r.normal=normal;r.gap=gap;r.off=off;r.carrier=carrier;r.point=pt;
    r.key=(sh.b[0]*g.dim[1]+sh.b[1])*g.dim[2]+sh.b[2];
    for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
        double w=sh.value(a,b,c);if(w<=1.e-25)continue;
        int k=slots?slots[27*p+9*a+3*b+c]:sh.id(a,b,c,g);
        double z=w+dot(sh.grad(a,b,c,g.h),off);r.inv+=z*z/grid[10LL*k];
    }
    if(r.inv>1.e-12)rows[atomicAdd(count,1)]=r;
}
__global__ void make_rows(int n,GridSpec g,const double*x,const double*F,const double*half,const int*slots,
        const double*grid,Sole sole,Row* rows,int*count){
    int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
    if(absent(p))return;
    V xp=rd(x+3*p),hp=rd(half+3*p);Shape sh(xp,g);if(!sh.valid)return;
    V e[3],off{};double radius=0;
    for(int k=0;k<3;k++){e[k]=col(F+9*p,k)*hp[k];double l=norm(e[k]);radius+=l;
        if(fabs(e[k].z)>1.e-11*l)off+=e[k]*(e[k].z>0?-1:1);}
    if(xp.z+off.z<.3*g.h)make_row(p,1,g,sh,slots,grid,off,{0,0,1},{},{},xp.z+off.z,rows,count);
    if(!sole.field)return;
    V q=sole.local(xp);for(int k=0;k<3;k++)
        if(q[k]<sole.lower[k]-radius||q[k]>sole.lower[k]+(sole.dims[k]-1)*sole.pitch+radius)return;
    double center;V norm0;if(sole.sample(q,center,norm0)&&center>=1.75*radius+.3*g.h)return;
    V best{},normal{};double gap=INFINITY;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){
        V s=e[0]*a+e[1]*b+e[2]*c,norm1;double d;
        if(!sole.sample(sole.local(xp+s),d,norm1))continue;
        if(d>gap+1.e-12 || (fabs(d-gap)<=1.e-12&&norm(s)>=norm(best)))continue;
        best=s;gap=d;normal=norm1;
    }
    if(gap<.3*g.h){
        V point=xp+best-normal*gap;
        make_row(p,2,g,sh,slots,grid,best,normal,(sole.velocity+cross(sole.omega,point-sole.center))*(-1),point,gap,rows,count);
    }
}
__global__ void row_keys(int n,const Row*r,int64_t*key,int*cell){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){cell[i]=r[i].key;key[i]=(int64_t(r[i].key)<<32)|((unsigned(r[i].p)<<1)|(r[i].kind-1));}
}
__global__ void project_cells(int n,GridSpec g,double dt, double mu, const int*cell,const int*ptr,const int*order,
        const double*x,const int*slots,Row*rows,double*grid,int color,double*work){
    int u=blockIdx.x*blockDim.x+threadIdx.x;if(u>=n)return;int k=cell[u];
    int bx=k/(g.dim[1]*g.dim[2]),by=(k/g.dim[2])%g.dim[1],bz=k%g.dim[2];
    if((bx%3)*9+(by%3)*3+bz%3!=color)return;
    for(int e=ptr[u];e<ptr[u+1];e++){
        Row&r=rows[order[e]];Shape sh(rd(x+3*r.p),g);V rel=r.carrier;double coeff[27];int ids[27];
        for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){
            int s=9*a+3*b+c;double w=sh.value(a,b,c);coeff[s]=0;if(w<=1.e-25)continue;
            ids[s]=slots?slots[27*r.p+s]:sh.id(a,b,c,g);coeff[s]=w+dot(sh.grad(a,b,c,g.h),r.off);
            rel+=rd(grid+10LL*ids[s]+1)*coeff[s];
        }
        double vn=dot(rel,r.normal),limit=r.gap<0?-.08*r.gap/dt:-r.gap/dt;
        double jn=fmax(0.,r.jn+(limit-vn)/r.inv);V jt=r.jt-(rel-r.normal*vn)*(1/r.inv);
        double len=norm(jt),cap=jn*(r.kind==1?.18:mu);if(len>cap)jt=jt*(cap/len);
        V J=r.normal*(jn-r.jn)+jt-r.jt;r.jn=jn;r.jt=jt;
        if(dot(J,J)==0.)continue;
        double real=dot(rel-r.carrier,J)+.5*r.inv*dot(J,J);
        atomicAdd(work+2*(r.kind-1),real);atomicAdd(work+2*(r.kind-1)+1,dot(r.carrier,J));
        for(int s=0;s<27;s++)if(coeff[s]!=0){
            double* q=grid+10LL*ids[s];wr(q+1,rd(q+1)+J*(coeff[s]/q[0]));
        }
    }
}
__global__ void row_diag(int n,const Row*r,double*diag){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const Row& e=r[i];double*o=diag+10LL*i;o[0]=e.p;o[1]=e.kind;o[2]=e.jn;
    wr(o+3,e.normal*e.jn+e.jt);wr(o+6,e.point);o[9]=e.gap;
}
extern "C" int row_size(){return sizeof(Row);}
extern "C" int contacts_gpu(int n,GridSpec g,const double*x,const double*F,const double*half,const int*slots,const double*grid,
    const float*sdf,const int*dims,const double*lower,double pitch,BodyPose pose,Row*r,int*count){
    Sole sole{};sole.field=sdf;sole.pitch=pitch;sole.lower={lower[0],lower[1],lower[2]};sole.center=pose.center;
    for(int i=0;i<3;i++)sole.dims[i]=dims[i];for(int i=0;i<9;i++)sole.R[i]=pose.rot[i];
    sole.velocity=pose.velocity;sole.omega=pose.omega;
    LAUNCH(n,make_rows,g,x,F,half,slots,grid,sole,r,count);
}
extern "C" int keys_gpu(int n,const Row*r,int64_t*keys,int*cells){LAUNCH(n,row_keys,r,keys,cells);}
extern "C" int project_gpu(int n,GridSpec g,double dt,double mu,const int*cell,const int*ptr,const int*order,
    const double*x,const int*slots,Row*rows,double*grid,int it,double*work){
    for(int s=0;s<it;s++)for(int c=0;c<27;c++)
        project_cells<<<(n+127)/128,128>>>(n,g,dt,mu,cell,ptr,order,x,slots,rows,grid,c,work);
    return cudaGetLastError();
}
extern "C" int contact_diag_gpu(int n,const Row*r,double*d){LAUNCH(n,row_diag,r,d);}

