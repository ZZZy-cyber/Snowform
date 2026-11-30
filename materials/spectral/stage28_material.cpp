#include "stage28_material.hpp"
extern "C" int trial28(int n,const double* F,const double* m,double* h,double* o){
    for(int i=0;i<n;++i)if(!snow28::trial(F+9*i,m+12*i,h+16*i,o+50*i))return i+1;
    return 0;
}
extern "C" int damage28(int n,const double* eq,const double* m,double* h,double* o,double tail){
    for(int i=0;i<n;++i)if(!snow28::damage(eq[i],m+12*i,h+16*i,o+50*i,tail))return i+1;
    return 0;
}
