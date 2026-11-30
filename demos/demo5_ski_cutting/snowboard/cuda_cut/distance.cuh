// Exact separable squared Euclidean distance in voxel units. Each lane owns
// one whole line and its envelope. Independent lines advance concurrently.
#pragma once
#ifdef __CUDACC__
__global__ void seedDistance(const unsigned char* mask,float* values,int n,bool target){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) values[i]=(bool(mask[i])==target)?0.f:1.e7f;
}
__global__ void distanceLines(const float* src,float* dst,int lines,int length,int stride,
                              int* sites,double* edges){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lines)return;
    int base=(line/stride)*stride*length+line%stride;
    sites+=line*length;edges+=line*length;
    int k=0;sites[0]=0;edges[0]=-1.e30;
    for(int q=1;q<length;++q){
        double cut;
        do{
            int p=sites[k];
            cut=(double(src[base+q*stride])+q*q-double(src[base+p*stride])-p*p)/(2.*(q-p));
            if(k==0 || cut>edges[k])break;
            --k;
        }while(true);
        ++k;sites[k]=q;edges[k]=cut;
    }
    int last=k;k=0;
    for(int q=0;q<length;++q){
        while(k<last && edges[k+1]<q)++k;
        int p=sites[k];dst[base+q*stride]=(q-p)*(q-p)+src[base+p*stride];
    }
}
__global__ void inflateMask(unsigned char* mask,const float* toSolid,int n,double d,double support){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)mask[i]=mask[i] || (sqrt(double(toSolid[i]))-.5)*d<=support+.75*d;
}
__global__ void signedDistance(const unsigned char* mask,const float* exterior,const float* interior,
                               float* field,int n,double pitch,double support){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        double distance=mask[i]?-(sqrt(double(interior[i]))-.5):(sqrt(double(exterior[i]))-.5);
        field[i]=float(distance*pitch+support);
    }
}
inline void buildDeviceDistance(Buffer<float>& field,const unsigned char* hostMask,int x,int y,int z,double d){
    const int n=x*y*z,blocks=(n+255)/256;
    const double support=.39*.024;
    Buffer<unsigned char> mask;mask.resize(n);
    Buffer<float> scratch,exterior,interior;scratch.resize(n);exterior.resize(n);interior.resize(n);
    Buffer<int> sites;sites.resize(n);Buffer<double> edges;edges.resize(n);
    field.resize(n);float* output=field.ptr;
    checked(cudaMemcpy(mask.ptr,hostMask,n,cudaMemcpyHostToDevice));
    auto transform=[&](float* result,bool target){
        seedDistance<<<blocks,256>>>(mask.ptr,scratch.ptr,n,target);
        distanceLines<<<(y*z+127)/128,128>>>(scratch.ptr,result,y*z,x,y*z,sites.ptr,edges.ptr);
        distanceLines<<<(x*z+127)/128,128>>>(result,scratch.ptr,x*z,y,z,sites.ptr,edges.ptr);
        distanceLines<<<(x*y+127)/128,128>>>(scratch.ptr,result,x*y,z,1,sites.ptr,edges.ptr);
    };
    transform(exterior.ptr,true);
    inflateMask<<<blocks,256>>>(mask.ptr,exterior.ptr,n,d,support);
    transform(exterior.ptr,true);transform(interior.ptr,false);
    signedDistance<<<blocks,256>>>(mask.ptr,exterior.ptr,interior.ptr,output,n,d,support);
    checked(cudaDeviceSynchronize());
}
#endif
