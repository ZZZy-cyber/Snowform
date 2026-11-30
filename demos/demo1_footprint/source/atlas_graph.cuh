// Each surviving reference edge contributes one union. Monotonically decreasing
// parent IDs give each material component its smallest reference point as root.
__device__ int atlas_find(int *parent, int p) {
    for (;;) {
        const int next = atomicAdd(parent + p, 0);
        if (next == p) return p;
        const int grand = atomicAdd(parent + next, 0);
        if (next != grand) atomicCAS(parent + p, next, grand);
        p = next;
    }
}

__global__ void atlas_union_kernel(int n, const int2 *edges, const unsigned char *broken,
                                   const unsigned char *failed, int *parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || broken[i]) return;
    const int2 edge = edges[i];
    if (failed && (failed[edge.x] || failed[edge.y])) return;
    int a = atlas_find(parent, edge.x), b = atlas_find(parent, edge.y);
    while (a != b) {
        const int high = max(a,b), low = min(a,b);
        const int previous = atomicCAS(parent+high, high, low);
        if (previous == high) return;
        a = atlas_find(parent, previous);
        b = atlas_find(parent, low);
    }
}

__global__ void atlas_roots_kernel(int n, const int *parent, int *root) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = i;
    while (p != parent[p]) p = parent[p];
    root[i] = p;
}

extern "C" int atlas_union_gpu(int n, const int2 *edges, const unsigned char *broken,
                               const unsigned char *failed, int *parent) {
    if (!n) return 0;
    LAUNCH(n,atlas_union_kernel,edges,broken,failed,parent);
}
extern "C" int atlas_roots_gpu(int n, const int *parent, int *root) {
    if (!n) return 0;
    LAUNCH(n,atlas_roots_kernel,parent,root);
}

// One block per endpoint in a k-d-tree broad phase. Work is batched by face.
// Near-boundary floating-point predicates are returned to the original CPU
// predicate instead of assigning a different material side by roundoff.
__global__ void atlas_disks_kernel(int rows, int particles, const int *faces, const int *ends,
                                  const int *ids, const double *x, const double *disks,
                                  const unsigned char *failed, long long *keys, int2 *amb,
                                  int *counts) {
    int row = blockIdx.x;
    if (row>=rows) return;
    int face=faces[row], a=ids[row];
    const double *disk=disks+7*face;
    V c=rd(disk), n=rd(disk+3), A=rd(x+3LL*a);
    double r=disk[6], tol=32.*2.220446049250313e-16*
        fmax(1.e-12,fmax(r,fmax(fabs(c.x),fmax(fabs(c.y),fabs(c.z)))));
    double da=dot(A-c,n);
    for(int j=row+1+threadIdx.x;j<ends[face];j+=blockDim.x) {
        int b=ids[j];
        if(!failed[a]&&!failed[b]) continue;
        V B=rd(x+3LL*b), dif=B-A;
        double d2=dot(dif,dif), limit=.005*.005;
        if(d2>limit+8.e-19) continue;
        double db=dot(B-c,n);
        bool uncertain=fabs(d2-limit)<8.e-19 || fabs(fabs(da)-tol)<tol*.1 || fabs(fabs(db)-tol)<tol*.1;
        double u=fabs(da)<=tol?0.:da, v=fabs(db)<=tol?0.:db;
        bool cross=(u<0.)!=(v<0.);
        bool hit=false;
        if(cross) {
            V offset=A+dif*(u/(u-v))-c;
            double radius2=(r+tol)*(r+tol), radial=dot(offset,offset);
            uncertain|=fabs(radial-radius2)<32.*2.220446049250313e-16*fmax(r*r,1.e-12);
            hit=radial<=radius2;
        }
        if(uncertain) {
            int slot=atomicAdd(counts+1,1);
            amb[slot]=make_int2(row,j);
        } else if(hit) {
            int slot=atomicAdd(counts,1);
            keys[slot]=(long long)min(a,b)*particles+max(a,b);
        }
    }
}
extern "C" int atlas_disks_gpu(int rows,int n,const int *faces,const int *ends,const int *ids,
                              const double *x,const double *disks,const unsigned char *failed,
                              long long *keys,int2 *amb,int *counts) {
    if(!rows)return 0;
    atlas_disks_kernel<<<rows,128>>>(rows,n,faces,ends,ids,x,disks,failed,keys,amb,counts);
    return cudaGetLastError();
}

// Deterministic first-fit in reference contact order. The fields are compacted
// on device; retry with a larger mask if a dense collision uses every color.
__global__ void atlas_color_kernel(int rows,int words,const int* support,
                                  unsigned long long* used,int* colors,int* maximum) {
    if(blockIdx.x || threadIdx.x)return;
    int total=0;
    for(int i=0;i<rows;++i) {
        int color=-1;
        for(int w=0;w<words;++w) {
            unsigned long long busy=0;
            for(int j=0;j<54;++j) {
                int f=support[54LL*i+j];if(f>=0)busy|=used[(long long)f*words+w];
            }
            if(~busy){color=64*w+__ffsll(~busy)-1;break;}
        }
        if(color<0){*maximum=-1;return;}
        colors[i]=color;total=max(total,color+1);
        for(int j=0;j<54;++j) {
            int f=support[54LL*i+j];if(f>=0)used[(long long)f*words+color/64]|=1ULL<<(color%64);
        }
    }
    *maximum=total;
}
extern "C" int atlas_color_gpu(int rows,int words,const int* support,unsigned long long* used,int* colors,int* maximum){
    atlas_color_kernel<<<1,1>>>(rows,words,support,used,colors,maximum);
    return cudaGetLastError();
}

