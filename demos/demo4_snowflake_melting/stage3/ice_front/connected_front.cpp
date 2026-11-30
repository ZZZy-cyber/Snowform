// Triangulate up to three directional, conservative nodal supports in one basal element.
// The planar arrangement and shared-edge indexing follow the Stage 2 front kernel.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>
using Point = std::array<double,3>;
using Poly = std::vector<Point>;
using Key = std::tuple<int,int,int64_t>;

static void add(Poly& p, const Point& u) {
    if (p.empty() || p.back() != u) p.push_back(u);
}

extern "C" int connected_front(int n, int nt, const int* tris, const double* slope,
                           const double* coeff, int max_new, int max_faces,
                           int* new_owner, double* bary, int* faces, int* owner, int* totals) {
    int nnew = 0, nf = 0;
    std::map<Key,int> edges;
    const Poly unit{{1,0,0},{0,1,0},{0,0,1}};
    const double tol=1.e-11;
    const int64_t quant=100000000000;
    for (int j=0; j<nt; ++j) {
        const int* t=tris+3*j;
        const double* slopes=slope+9*j;
        auto field=[&](int k,const Point& x){
            return x[k]-slopes[3*k]*x[0]-slopes[3*k+1]*x[1]-slopes[3*k+2]*x[2];
        };
        bool split=false, live=false;
        for (int k=0;k<3;k++) {
            if (coeff[t[k]]>0) {
                live = true;
                split |= slopes[3*k]+slopes[3*k+1]+slopes[3*k+2]>tol;
            }
        }
        if (!live) continue;
        if (!split) {
            if (nf>=max_faces) return 1;
            for (int k=0;k<3;k++) faces[3*nf+k]=t[k];
            owner[nf++]=j;
            continue;
        }
        std::vector<Poly> regions{unit};
        for (int k=0; k<3; ++k) {
            if (coeff[t[k]]<=0 || slopes[3*k]+slopes[3*k+1]+slopes[3*k+2]<=tol) continue;
            std::vector<Poly> next;
            for (const Poly& p:regions) {
                Poly lo,hi;
                for (size_t l=0; l<p.size(); ++l) {
                    const Point& a=p[l];
                    const Point& b=p[(l+1)%p.size()];
                    double ga=field(k,a), gb=field(k,b);
                    if (ga>=-tol) add(hi,a);
                    if (ga<=tol) add(lo,a);
                    if ((ga>tol && gb< -tol) || (ga< -tol && gb>tol)) {
                        double q=ga/(ga-gb);
                        Point u;
                        for (int m=0;m<3;++m) u[m]=a[m]+q*(b[m]-a[m]);

                        add(hi,u);add(lo,u);
                    }
                }
                if (lo.size()>=3) next.push_back(lo);
                if (hi.size()>=3) next.push_back(hi);
            }
            regions.swap(next);
        }
        std::map<Key,int> interior;
        for (const Poly& p: regions) {
            Point center{};
            for (const Point& v:p) for (int k=0;k<3;++k) center[k]+=v[k]/p.size();
            bool keep=false;
            for (int k=0;k<3;++k)
                keep |= coeff[t[k]]>0 && field(k,center)>0+tol;
            if (!keep) continue;
            std::vector<int> poly;
            for (const Point& v:p) {
                int corner=-1,side=-1;
                for (int k=0;k<3;++k) {
                    if (v[k]>1.-tol) corner=k;
                    if (v[k]<tol) side=k;
                }
                int idx;
                if (corner>=0) idx=t[corner];
                else {
                    Key key;
                    bool shared=side>=0;
                    if (shared) {
                        int a=(side+1)%3,b=(side+2)%3;
                        if (t[a]>t[b]) std::swap(a,b);
                        key=Key(t[a],t[b],std::llround(quant*v[b]));
                    } else key=Key(0,std::llround(1e8*v[0]),std::llround(quant*v[1]));
                    auto& ids=shared?edges:interior;
                    auto it=ids.find(key);
                    if (it!=ids.end()) idx=it->second;
                    else {
                        if (nnew>=max_new) return 2;
                        idx=n+nnew; ids[key]=idx; new_owner[nnew]=j;
                        for (int k=0;k<3;++k) bary[3*nnew+k]=v[k];
                        ++nnew;
                    }
                }
                if (poly.empty() || poly.back()!=idx) poly.push_back(idx);
            }
            if (poly.size()>1 && poly.front()==poly.back()) poly.pop_back();
            for (size_t l=1;l+1<poly.size();++l) {
                if (nf>=max_faces) return 1;
                faces[3*nf]=poly[0];faces[3*nf+1]=poly[l];faces[3*nf+2]=poly[l+1];
                owner[nf++]=j;
            }
        }
    }
    totals[0]=nnew;totals[1]=nf;
    return 0;
}
