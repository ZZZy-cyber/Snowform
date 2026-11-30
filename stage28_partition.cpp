// Local material connectivity on the actual current MPM nodal support.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cmath>
extern "C" int snow28_partition(int n,int stride,int nn,const int *node,const double *weights,
        const int *row,const int *adj,const int *piece,const unsigned char *near,
        const double *exposed_normal,int *labels,double *normal_world) {
    std::vector<int> counts(nn+1,0);
    const int size=n*stride;
    for(int e=0;e<size;e++){if(node[e]>=0 && (!weights || weights[e]>0.))counts[node[e]+1]++;}
    for(int i=1;i<=nn;i++)counts[i]+=counts[i-1];
    std::vector<int> off=counts,slots(counts[nn]),pos(n,-1),parent,small;
    for(int e=0;e<size;e++)if(node[e]>=0 && (!weights || weights[e]>0.))slots[off[node[e]]++]=e;
    int split_nodes=0;
    for(int i=0;i<nn;i++){
        const int *list=slots.data()+counts[i];int m=counts[i+1]-counts[i];
        if(!m)continue;
        bool cut=false;int first=piece[list[0]/stride];bool multis=false;
        for(int j=0;j<m;j++){
            int p=list[j]/stride;labels[list[j]]=piece[p];cut|=near[p];multis|=piece[p]!=first;
        }
        if(!cut){split_nodes+=multis;continue;}
        parent.resize(m);small.resize(m);
        for(int j=0;j<m;j++){int p=list[j]/stride;pos[p]=j;parent[j]=j;small[j]=p;}
        auto find=[&](int a){while(a!=parent[a]){parent[a]=parent[parent[a]];a=parent[a];}return a;};
        for(int j=0;j<m;j++){
            int p=list[j]/stride;
            for(int r=row[p];r<row[p+1];r++){
                int k=pos[adj[r]];if(k<0 || k>=j)continue;
                int a=find(j),b=find(k);if(a!=b){parent[b]=a;small[a]=std::min(small[b],small[a]);}
            }
        }
        int groups=0;
        for(int j=0;j<m;j++)groups+=find(j)==j;
        if(groups>1){
            split_nodes++;
            std::vector<double> normals(3*m,0.);
            for(int j=0;j<m;j++){
                int p=list[j]/stride,h=find(j);labels[list[j]]=small[h];
                for(int k=0;k<3;k++)normals[3*h+k]+=exposed_normal[3*p+k];
            }
            for(int j=0;j<m;j++){
                int h=find(j);const double *a=&normals[3*h];double l=std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);
                if(l>1e-12)for(int k=0;k<3;k++)normal_world[3*list[j]+k]=a[k]/l;
            }
        }
        for(int j=0;j<m;j++)pos[list[j]/stride]=-1;
    }
    return split_nodes;
}
