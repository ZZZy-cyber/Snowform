// Transfer an existing physical branch to a crossing short bond. Each thread owns one bond.
// All positions and tolerances are in metres; separate bodies must not acquire new bonds.
__device__ V dual_normal(const double* F,V n){
    return cofactor_normal(F,n)*(1./det(F));
}
__global__ void crossed_ligament_kernel(int count,const int* edges,const long long* candidates,
        const double* X,const double* x,const double* F,const double* birth,
        const double* centers,const double* normals,const double* radii,
        const long long* keys,const long long* order,int nf,const long long* lo,const long long* shape,
        double cell,double wc,long long* owner,double* points,double* oriented){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    owner[i]=-1;int edge=candidates[i],a=edges[2LL*edge],b=edges[2LL*edge+1];
    V A=rd(X+3LL*a),B=rd(X+3LL*b),ab=B-A,mid=(A+B)*.5,dx=rd(x+3LL*b)-rd(x+3LL*a);
    // An intact affine neighbourhood can rotate or stretch; it has no displacement jump.
    V affine=(mv(F+9LL*a,ab)+mv(F+9LL*b,ab))*.5;
    if(norm(dx-affine)<=wc)return;
    long long bin[3];for(int k=0;k<3;++k)bin[k]=(long long)floor(mid[k]/cell)-lo[k];
    double best=INFINITY;int winner=-1;V point{},normal{};
    for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++)for(int w=-1;w<=1;w++){
        long long ix=bin[0]+u,iy=bin[1]+v,iz=bin[2]+w;
        if(ix<0||iy<0||iz<0||ix>=shape[0]||iy>=shape[1]||iz>=shape[2])continue;
        long long key=(ix*shape[1]+iy)*shape[2]+iz;
        int low=0,high=nf;
        while(low<high){int qi=low+(high-low)/2;if(keys[qi]<key)low=qi+1;else high=qi;}
        for(int qi=low;qi<nf&&keys[qi]==key;++qi){
            int j=order[qi];V c=rd(centers+3LL*j),n=rd(normals+3LL*j);
            double radius=radii[j];
            double tol=32.*2.220446049250313e-16*fmax(radius,fmax(norm(A),norm(B)));
            double da=dot(A-c,n),db=dot(B-c,n);
            if(!((da < -tol && db > tol)||(db < -tol && da > tol)))continue;
            V hit=A+ab*(da/(da-db));double radial=norm(hit-c);
            if(radial>=radius-tol)continue;
            if(db<da)n=n*(-1.);
            V spatial=dual_normal(F+9LL*a,n)+dual_normal(F+9LL*b,n);
            double mag=norm(spatial);if(!(mag>1.e-12))continue;
            spatial=spatial*(1./mag);
            double width=dot(ab,n)*.5*(1./norm(dual_normal(birth+9LL*a,n))+1./norm(dual_normal(birth+9LL*b,n)));
            if(!(dot(dx,spatial)-width>wc+tol))continue;
            double score=radial/radius;
            if(score<best||(score==best&&j<winner)){winner=j;best=score;point=hit;normal=n;}
        }
    }
    if(winner>=0){owner[i]=winner;wr(points+3LL*i,point);wr(oriented+3LL*i,normal);}
}
extern "C" int crossed_ligament_gpu(int count,const int* edges,const long long* ids,
        const double* X,const double* x,const double* F,const double* birth,const double* centers,
        const double* normals,const double* radii,const long long* keys,const long long* order,int nf,
        const long long* lo,const long long* shape,double cell,double wc,long long* owner,double* points,double* oriented){
    if(count)crossed_ligament_kernel<<<(count+127)/128,128>>>(count,edges,ids,X,x,F,birth,centers,normals,
                radii,keys,order,nf,lo,shape,cell,wc,owner,points,oriented);
    return cudaGetLastError();
}

__global__ void certify_lips_kernel(int count,const int* edges,const long long* ids,
        const double* X,const double* x,const double* F,const double* birth,const int* branch,const int* primary,
        const double* bc,const double* br,const double* pc,const double* pr,const double* normals,
        const double* hits,double wc,unsigned char* ok){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    int e=ids[i],a=edges[2LL*e],b=edges[2LL*e+1],j=branch[e];bool local=j>=0;
    if(!local)j=primary[e];if(j<0)return;
    V c=rd((local?bc:pc)+3LL*j),n=rd(normals+3LL*e),A=rd(X+3LL*a),B=rd(X+3LL*b),ab=B-A;
    double da=dot(A-c,n),db=dot(B-c,n),r=(local?br:pr)[j];
    double tol=32.*2.220446049250313e-16*fmax(r,fmax(norm(A),norm(B)));
    if(!((da < -tol && db > tol)||(db < -tol && da > tol)))return;
    V hit=A+ab*(da/(da-db));
    if(norm(hit-c)>=r-tol||norm(rd(hits+3LL*e)-c)>r+tol)return;
    if(db<da)n=n*(-1.);
    V dx=rd(x+3LL*b)-rd(x+3LL*a),pred=(mv(F+9LL*a,ab)+mv(F+9LL*b,ab))*.5;
    if(norm(dx-pred)<=wc)return;
    V spatial=dual_normal(F+9LL*a,n)+dual_normal(F+9LL*b,n);double mag=norm(spatial);
    if(!(mag>1.e-12))return;
    double width=dot(ab,n)*.5*(1./norm(dual_normal(birth+9LL*a,n))+1./norm(dual_normal(birth+9LL*b,n)));
    ok[i]=dot(dx,spatial)/mag-width>wc+tol;
}
extern "C" int certify_lips_gpu(int count,const int* e,const long long* ids,const double* X,const double* x,
        const double* F,const double* birth,const int* b,const int* p,const double* bc,const double* br,
        const double* pc,const double* pr,const double* n,const double* hit,double wc,unsigned char* ok){
    if(count)certify_lips_kernel<<<(count+127)/128,128>>>(count,e,ids,X,x,F,birth,b,p,bc,br,pc,pr,n,hit,wc,ok);
    return cudaGetLastError();
}
