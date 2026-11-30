// Local enrichment only on nodes where both sides of a certified aperture
// would otherwise receive the same velocity. The original mass is scattered once.
__device__ bool bonded_to(Columns q,const long long* cut,int nc,int i,int j,double short2){
    if(i==j)return false;
    V dx=q.pos(i)-q.pos(j);
    return dot(dx,dx)<=short2&&!q.cut(i,j,cut,nc)&&!q.cut(i,j,q.broken,q.nb);
}
__global__ void open_slots_kernel(int blocks,Columns q,double hp,const long long* cut,int nc,
        const unsigned char* failed,const long long* incidents,const long long* bond_id,
        const int* so,const long long* ab,const int* ep_slot,const double* centers,
        const double* normals,const double* radii,const long long* member_ptr,
        const long long* members,const int* offsets,int base_fields,int* slots,int* used){
    int group=blockIdx.x,lane=threadIdx.x;if(group>=blocks)return;
    __shared__ int old,move,anchor,score[2];__shared__ V c,n,origin;__shared__ double radius;
    long long first=member_ptr[group],last=member_ptr[group+1];double short2=(1.81*hp)*(1.81*hp);
    for(int k=so[group];k<so[group+1];++k){
        __syncthreads();
        int incidence=incidents[k],bond=bond_id[incidence],a=ab[2LL*bond],b=ab[2LL*bond+1];
        if(!lane){
            int sa=slots[27LL*a+ep_slot[2LL*incidence]],sb=slots[27LL*b+ep_slot[2LL*incidence+1]];
            old=sa==sb?sa:-1;score[0]=score[1]=0;
        }
        __syncthreads();
        if(old<0)continue;
        // Attach the better supported lip to the continuous field. A healthy
        // neighbour has precedence over all failed neighbours at this node.
        int l=0,r=0;
        for(long long m=first+lane;m<last;m+=blockDim.x){
            int p=members[m],o=offsets[m];if(slots[27LL*p+o]!=old)continue;
            int value=failed[p]?1:int(last-first)+1;
            if(bonded_to(q,cut,nc,p,a,short2))l+=value;
            if(bonded_to(q,cut,nc,p,b,short2))r+=value;
        }
        if(l)atomicAdd(score,l);if(r)atomicAdd(score+1,r);
        __syncthreads();
        if(!lane){
            move=score[0]<score[1]?a:b;anchor=move==a?b:a;
            c=rd(centers+3LL*bond);n=rd(normals+3LL*bond);radius=radii[bond];
            if(dot(q.pos(move)-c,n)<0.)n=n*(-1.);
            origin=q.pos(anchor);atomicAdd(used,1);
        }
        __syncthreads();
        for(long long m=first+lane;m<last;m+=blockDim.x){
            int p=members[m],o=offsets[m];int& slot=slots[27LL*p+o];
            if(slot!=old||!failed[p]||p==anchor)continue;
            V X=q.pos(p);double d=dot(X-c,n),d0=dot(origin-c,n);
            if(d<=0.)continue;
            V intersect=origin+(X-origin)*(-d0/(d-d0));
            bool sees=norm(intersect-c)<radius;
            if(p==move||sees||bonded_to(q,cut,nc,p,move,short2))slot=base_fields+k;
        }
        __syncthreads();
    }
}
extern "C" int open_slots_gpu(int blocks,Columns q,double hp,const long long* cut,int nc,
        const unsigned char* failed,const long long* incidents,const long long* bond_id,const int* so,
        const long long* ab,const int* ep_slot,const double* c,const double* n,const double* r,
        const long long* mp,const long long* members,const int* offsets,int base_fields,int* slots,int* used){
    if(blocks)open_slots_kernel<<<blocks,128>>>(blocks,q,hp,cut,nc,failed,incidents,bond_id,so,ab,ep_slot,c,n,r,mp,members,offsets,base_fields,slots,used);
    return cudaGetLastError();
}
