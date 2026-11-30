// Equivalent sequential color sweeps with disjoint field supports within each launch.
extern "C" int pair_sweep_gpu(int colors,const int* offsets,const int* order,PairRow* rows,double* grid,
                               double dt,double friction,double* work){
    for(int c=0;c<colors;c++){
        int count=offsets[c+1]-offsets[c];
        if(count)pair_project_kernel<<<(count+127)/128,128>>>(count,rows,order+offsets[c],grid,dt,friction,work);
    }
    return cudaGetLastError();
}

