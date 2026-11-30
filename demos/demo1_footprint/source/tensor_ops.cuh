#pragma once
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/limits>
namespace sf_tensor {
template<class T> __device__ T max(T a,T b){return a<b?b:a;}
template<class T> __device__ T min(T a,T b){return b<a?b:a;}
template<class P,class Q> __device__ Q copy(P begin,P end,Q dest){while(begin!=end)*dest++=*begin++;return dest;}
template<class P,class Q> __device__ Q copy_n(P begin,int n,Q dest){for(int k=0;k<n;k++)*dest++=*begin++;return dest;}
template<class P> __device__ P max_element(P begin,P end){P best=begin;for(P p=begin;p!=end;++p)if(*best<*p)best=p;return best;}
}

