// Managed allocations keep the solver ABI usable by the existing cache writer.
// No host access occurs between the substeps of a physical exposure.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#define DEV __device__
inline void checked(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
inline void* allocate_bytes(size_t bytes) {
    void* p; checked(cudaMallocManaged(&p,bytes)); return p;
}
inline void release_bytes(void* p) { if (p) cudaFree(p); }
#else
// Used by the host parity test only. Production builds require nvcc.
#define HD
#define DEV
inline void* allocate_bytes(size_t bytes) { return ::operator new(bytes); }
inline void release_bytes(void* p) { ::operator delete(p); }
#endif

template<class T> struct Buffer {
    T* ptr=nullptr;
    int n=0,capacity=0;
    Buffer()=default;
    Buffer(size_t count,T val=T{}) { reserve(count); n=count; std::fill(begin(),end(),val); }
    Buffer(const T* first,const T* last) { assign(first,last); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { release_bytes(ptr); }
    HD T* begin() {return ptr;}
    HD const T* begin()const{return ptr;}
    HD T* end() {return ptr+n;}
    HD const T* end()const{return ptr+n;}
    HD int size()const{return n;}
    HD bool empty()const{return n==0;}
    HD T& operator[](size_t i){return ptr[i];}
    HD const T& operator[](size_t i)const{return ptr[i];}
    HD const T& front()const{return ptr[0];}
    HD const T& back()const{return ptr[n-1];}
    HD void clear(){n=0;}
    void reserve(size_t count){
        if(count<=size_t(capacity))return;
        if(count>2147483647u)throw std::length_error("CUDA buffer exceeds index range");
        T* next=static_cast<T*>(allocate_bytes(sizeof(T)*count));
        if(n)std::copy(begin(),end(),next);
        release_bytes(ptr);ptr=next;capacity=int(count);
    }
    void assign(const T* first,const T* last){
        reserve(last-first);n=int(last-first);std::copy(first,last,ptr);
    }
    HD void resize(int s){
#ifdef __CUDA_ARCH__
        if(s>capacity)asm("trap;");
#else
        reserve(s);
#endif
        n=s;
    }
    HD void push_back(T item){int i=n;resize(n+1);ptr[i]=item;}
};
HD inline void add(double& dst,double value){
#ifdef __CUDA_ARCH__
    atomicAdd(&dst,value);
#else
    dst+=value;
#endif
}
HD inline int next_index(int& dst,int increment=1){
#ifdef __CUDA_ARCH__
    return atomicAdd(&dst,increment);
#else
    int old=dst;dst+=increment;return old;
#endif
}
HD inline void peak(double& dst,double value){
#ifdef __CUDA_ARCH__
    // Peaks start at zero. Negative bed clearances must never enter the unsigned ordering.
    if (!(value > 0.0)) return;
    atomicMax(reinterpret_cast<unsigned long long*>(&dst),__double_as_longlong(value));
#else
    dst=std::max(dst,value);
#endif
}

HD inline double takeMin(double& dst,double value){
#ifdef __CUDA_ARCH__
    auto ptr=reinterpret_cast<unsigned long long*>(&dst);
    unsigned long long old=atomicCAS(ptr,0ULL,0ULL);
    while(value<__longlong_as_double(old)){
        unsigned long long seen=atomicCAS(ptr,old,__double_as_longlong(value));
        if(seen==old)break;
        old=seen;
    }
    return __longlong_as_double(old);
#else
    double old=dst;dst=std::min(old,value);return old;
#endif
}
