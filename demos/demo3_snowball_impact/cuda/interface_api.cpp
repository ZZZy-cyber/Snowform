#include "transport_kernel.cpp"
extern "C" void sf_patch_card(Engine* s, double peak,double onset,double release,double preload) {
    s->interface.peakPa=peak;s->interface.onset=onset;s->interface.release=release;s->interface.preloadPa=preload;
}
extern "C" void sf_patch_dump(Engine* s, unsigned char* flags, double* ledger) {
    for(size_t i=0;i<s->patches.size();i++)flags[i]=s->patches[i].active;
    auto &p=s->interface;
    double a[]={p.work,p.dissipation,p.storage,double(p.captures[0]),double(p.captures[1]),double(p.releases[0]),double(p.releases[1])};
    std::copy(a,a+7,ledger);
}

