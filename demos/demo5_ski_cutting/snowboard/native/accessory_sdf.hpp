// Exact separable squared-distance transform on the voxel grid (Felzenszwalb/Huttenlocher).
// The voxel mask is the union of the same closed boot and binding parts used in the image.
#pragma once
struct AccessoryField {
    int dims[3]={0,0,0};
    double pitch=0;
    V origin{};
    std::vector<float> field;
    int slot(int i,int j,int k)const{return (i*dims[1]+j)*dims[2]+k;}
    std::vector<float> distances(const unsigned char* mask,bool target)const{
        int cells=dims[0]*dims[1]*dims[2];
        std::vector<float> values(cells);
        for(int i=0;i<cells;i++)values[i]=(bool(mask[i])==target?0.f:1.e7f);
        int nmax=std::max({dims[0],dims[1],dims[2]});
        std::vector<int> sites(nmax);
        std::vector<double> edges(nmax+1),f(nmax);
        auto line=[&](int start,int stride,int n){
            for(int q=0;q<n;q++)f[q]=values[start+q*stride];
            int k=0;sites[0]=0;edges[0]=-1.e30;edges[1]=1.e30;
            for(int q=1;q<n;q++){
                double s;
                do {
                    int p=sites[k];s=(f[q]+q*q-f[p]-p*p)/(2.*(q-p));
                    if(s>edges[k])break;
                    k--;
                }while(k>=0);
                ++k;sites[k]=q;edges[k]=s;edges[k+1]=1.e30;
            }
            k=0;
            for(int q=0;q<n;q++){
                while(edges[k+1]<q)++k;
                int p=sites[k];values[start+q*stride]=float((q-p)*(q-p)+f[p]);
            }
        };
        for(int j=0;j<dims[1];j++)for(int k=0;k<dims[2];k++)line(slot(0,j,k),dims[1]*dims[2],dims[0]);
        for(int i=0;i<dims[0];i++)for(int k=0;k<dims[2];k++)line(slot(i,0,k),dims[2],dims[1]);
        for(int i=0;i<dims[0];i++)for(int j=0;j<dims[1];j++)line(slot(i,j,0),1,dims[2]);
        return values;
    }
    void configure(int ni,int nj,int nk,double d,V lo,const unsigned char* mask){
        dims[0]=ni;dims[1]=nj;dims[2]=nk;pitch=d;origin=lo;
        // Signed distance to the UNION inflated by the MPM quadrature radius.
        // A finite snow parcel cannot enter narrow gaps between boot, straps and deck.
        auto toOriginal=distances(mask,true);
        std::vector<unsigned char> expanded(toOriginal.size());
        const double support=.39*.024;
        for(size_t i=0;i<expanded.size();i++)
            expanded[i]=mask[i]||(std::sqrt(toOriginal[i])-.5)*d <= support+.75*d;
        auto outside=distances(expanded.data(),true),inside=distances(expanded.data(),false);
        field.resize(outside.size());
        for(size_t q=0;q<field.size();q++){
            double dist=expanded[q]?-(std::sqrt(inside[q])-.5)*d:(std::sqrt(outside[q])-.5)*d;
            field[q]=float(dist+support);
        }
    }
    bool sample(V q,double radius,double& gap,V& normal)const{
        if(field.empty())return false;
        V g=(q-origin)*(1./pitch);
        int i=int(std::floor(g.x)),j=int(std::floor(g.y)),k=int(std::floor(g.z));
        if(i<0||j<0||k<0||i+1>=dims[0]||j+1>=dims[1]||k+1>=dims[2])return false;
        double x=g.x-i,y=g.y-j,z=g.z-k;
        gap=0;normal={};
        for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
            double h=field[slot(i+a,j+b,k+c)],wx=a?x:1-x,wy=b?y:1-y,wz=c?z:1-z;
            gap+=wx*wy*wz*h;
            normal+=V{(a?1.:-1.)*wy*wz*h,(b?1.:-1.)*wx*wz*h,(c?1.:-1.)*wx*wy*h};
        }
        if(gap>radius)return false;
        double n=mag(normal);
        if(n>1.e-14)normal=normal*(1./n);
        else normal={0.,std::copysign(1.,q.y),0.};
        return true;
    }
};
