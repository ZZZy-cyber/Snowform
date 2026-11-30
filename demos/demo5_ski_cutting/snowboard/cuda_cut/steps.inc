// One kernel boundary between each pair of stages. Geometry/bonds are born in
// original source order. Grid scatter and gather use independent particle lanes.
HD int slot(long long key,bool create){
    unsigned long long bits=static_cast<unsigned long long>(key);
    bits^=bits>>30;bits*=0xbf58476d1ce4e5b9ULL;bits^=bits>>27;
    const unsigned mask=keys.size()-1;
    for(unsigned i=unsigned(bits)&mask;;i=(i+1)&mask){
        long long prior;
#ifdef __CUDA_ARCH__
        prior=create ? static_cast<long long>(atomicCAS(
            reinterpret_cast<unsigned long long*>(keys.ptr+i),~0ULL,
            static_cast<unsigned long long>(key))) : keys[i];
#else
        prior=keys[i];if(create && prior==-1)keys[i]=key;
#endif
        if(prior==key)return i;
        if(prior==-1){
            if(!create)return -1;
            activeNodes.ptr[next_index(activeNodes.n)]=i;
            return i;
        }
    }
}
HD void forces(int i,double dt){
    Point& s=particles[i];if(s.state>=3)return;
    w[i]+=torque[i]*(dt/(.40*m[i]*std::pow(.43*h,2)));
    if(s.state==2)return;
    double K=s.density>200?93000.:18000.;
    double pressure=maximum(0.,-K*(std::log(s.J)+s.alpha)/s.J);
    stencil(x[i],[&](long long key,double W,V dw){
        Node& g=grid[slot(key,true)];
        const auto& d=s.dev;
        V stress{d[0]*dw.x+d[1]*dw.y+d[2]*dw.z,d[3]*dw.x+d[4]*dw.y+d[5]*dw.z,d[6]*dw.x+d[7]*dw.y+d[8]*dw.z};
        add(g.mass,m[i]*W);addV(g.mom,v[i]*(m[i]*W));
        addV(g.force,(dw*pressure-stress)*(s.volume*s.J)+body[i]*W);
    });
}
HD bool refreshWake()const{return ((step+1)%2==1) && (mode==1 || replayIDs.empty());}
HD void clearCeiling(int lane,int stride){
    if(refreshWake())for(int j=lane;j<ceilingCells.n;j+=stride)ceiling[ceilingCells[j]]=1.e10;
}
HD void resetStep(){
    if(refreshWake())ceilingCells.clear();
    activeNodes.clear();landing.clear();
}
HD void sampleWake(int k,const Pose& pose){
    if(!refreshWake() || pose.o.y>=24.)return;
    V point=world(pose,wakeSamples[k]);
    int ix=int(std::round((point.x-x0)/h)),iy=int(std::round((point.y-y0)/h));
    wakeCandidates[k]={-1,0};
    if(ix<2 || ix>=nx-2 || iy<2 || iy>=ny-2 || point.z>initial[cell(ix,iy)]+.65)return;
    double bottom=point.z-.010;
    bool excavate=false;
    for(int j=iy-1;j<=iy+1;j++)for(int i=ix-1;i<=ix+1;i++){
        int ci=cell(i,j);
        double old=takeMin(ceiling[ci],bottom);
        if(old>1.e9)ceilingCells.ptr[next_index(ceilingCells.n)]=ci;
        if(initial[ci]-supportSink(ci)-bottom>excavated[ci]*dz)excavate=true;
    }
    if(excavate)wakeCandidates[k]={cell(ix,iy),point.z};
}
HD void beginStep(const Pose& p){
    ++step;
    if(!replayIDs.empty()){
        while(replayCursor<size_t(replayIDs.size()) && replaySteps[replayCursor]==step){
            int id=replayIDs[replayCursor++],ci=id/layers;
            activate(ci%nx,ci/nx,id%layers);
            surface[ci]-=dz;++excavated[ci];
        }
    }
    if(step%2==0 || (mode!=1 && !replayIDs.empty()) || p.o.y>=24.)return;
    // Preserve source/bond birth order after parallel swept-surface sampling.
    if(replayIDs.empty())for(auto candidate:wakeCandidates){
        if(candidate.cell<0)continue;
        int ix=candidate.cell%nx,iy=candidate.cell/nx;
        for(int j=iy-1;j<=iy+1;j++)for(int i=ix-1;i<=ix+1;i++){
            int ci=cell(i,j);
            int n=std::clamp(int(std::ceil((initial[ci]-supportSink(ci)-candidate.z+.010)/dz)),0,layers);
            for(int k=excavated[ci];k<n;k++){
                activate(i,j,k);surface[ci]-=dz;++excavated[ci];
            }
        }
    }
    if(mode==1)remobilizeDeposits();
}
HD void requestLanding(int i,int ci){
    // All particles read the same bed during gather. Commit receiving-cell
    // capacities after gather, so two particles never claim the same volume.
    particles[i].state=3;
    landing.ptr[next_index(landing.n)]={i,ci};
}
HD void finishStep(double dt){
    for(auto entry:landing)settle(entry.i,entry.cell);
    consolidate(dt);
    if(step%16==0)relaxDeposits();
    clock+=dt;
}
