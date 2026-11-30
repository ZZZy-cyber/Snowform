// Only enumerate local representatives on affected stencils. Physical labels are supplied by the native atlas.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using i64=int64_t;
struct Packet {std::vector<int> slots,marked,lip,sat;int nfields;};
extern "C" Packet* assemble_slots(int n,int nn,const int*node,const int*label,const int*comp,int ambient,int count,const int*edges){
    auto*p=new Packet;p->slots.resize(27ULL*n);p->nfields=nn;
    std::vector<int> first(nn,-1);std::vector<char> marked(nn,0),split(nn,0);
    std::unordered_map<i64,int> extra;
    for(int e=0;e<n*27;e++){
        int j=node[e],l=label[e];p->slots[e]=j;if(j<0)continue;
        if(comp[e/27]!=ambient)marked[j]=1;
        if(first[j]<0){first[j]=l;continue;}if(first[j]==l)continue;
        marked[j]=split[j]=1;i64 key=(i64(j)<<32)|uint32_t(l);
        auto row=extra.emplace(key,p->nfields);
        if(row.second)++p->nfields;p->slots[e]=row.first->second;
    }
    for(int j=0;j<nn;j++)if(marked[j])p->marked.push_back(j);
    for(int q=0;q<count;q++){
        int a=edges[2*q],b=edges[2*q+1];if(comp[a]!=comp[b])continue;bool hit=false;
        for(int k=0;k<27&&!hit;k++){int id=node[27*a+k];if(id<0||!split[id])continue;
            for(int l=0;l<27;l++)if(node[27*b+l]==id && p->slots[27*a+k]!=p->slots[27*b+l]){hit=true;break;}}
        if(hit)p->lip.push_back(q);
    }
    if(*std::min_element(comp,comp+n)!=*std::max_element(comp,comp+n)){
        std::unordered_map<int,std::vector<int>> bins;
        for(int j=0;j<n*27;j++)if(node[j]>=0&&split[node[j]])bins[node[j]].push_back(j/27);
        std::unordered_set<i64> keys;
        for(auto& bin:bins){const auto& list=bin.second;
            for(size_t j=0;j<list.size();j++)for(size_t k=j+1;k<list.size();k++){
                int a=list[j],b=list[k];if(comp[a]!=comp[b])keys.insert((i64(a)<<32)|uint32_t(b));
            }
        }
        std::vector<i64> ordered(keys.begin(),keys.end());std::sort(ordered.begin(),ordered.end());
        for(auto key:ordered){p->sat.push_back(key>>32);p->sat.push_back(int(key));}
    }
    return p;
}
extern "C" void slot_dims(Packet*p,int*out){out[0]=p->nfields;out[1]=p->marked.size();out[2]=p->lip.size();out[3]=p->sat.size()/2;}
extern "C" void slot_copy(Packet*p,int*slots,int*marked,int*lip,int*sat){
    std::copy(p->slots.begin(),p->slots.end(),slots);std::copy(p->marked.begin(),p->marked.end(),marked);
    std::copy(p->lip.begin(),p->lip.end(),lip);std::copy(p->sat.begin(),p->sat.end(),sat);delete p;
}


// First-fit in original candidate order. Each word tracks occupied stencil colors of a field.
extern "C" int color_supports(int n,const int*fields,int*colors){
    std::unordered_map<int,std::vector<uint64_t>> busy;
    std::vector<uint64_t> mask;
    int total=0;
    for(int i=0;i<n;++i){
        mask.assign((total+63)/64,0);
        for(int k=0;k<54;k++){
            int f=fields[54*i+k];if(f<0)continue;
            auto it=busy.find(f);if(it==busy.end())continue;
            for(size_t w=0;w<it->second.size();w++)mask[w]|=it->second[w];
        }
        int c=0;
        for(uint64_t word:mask){
            if(~word){c+=__builtin_ctzll(~word);break;}
            c+=64;
        }
        total=std::max(total,c+1);colors[i]=c;
        for(int k=0;k<54;k++){
            int f=fields[54*i+k];if(f<0)continue;
            auto& b=busy[f];if(b.size()<=size_t(c/64))b.resize(c/64+1);
            b[c/64]|=(uint64_t(1)<<(c%64));
        }
    }
    return total;
}

// A positive result certifies that every newly removed edge still has a material path.
// A negative result delegates to the complete surviving graph, including long paths.
extern "C" int alternate_paths(int count,const int*changed,const int*pair,const int*row,const int*adj,
                               const int*edge,const unsigned char*broken,int*marks,int generation){
    int queue[192];
    for(int k=0;k<count;k++){
        const int e=changed[k],a=pair[2*e],b=pair[2*e+1];int start=0,end=1;
        int stamp=generation+k;queue[0]=a;marks[a]=stamp;
        // Explicitly try one-hop common neighbors before bounded BFS.
        bool found=false;
        for(int i=row[b];i<row[b+1];i++)if(!broken[edge[i]])marks[adj[i]]=-stamp;
        for(int i=row[a];i<row[a+1];i++)if(!broken[edge[i]]&&marks[adj[i]]==-stamp){found=true;break;}
        if(found)continue;
        while(start<end&&!found&&end<192){
            int p=queue[start++];
            for(int i=row[p];i<row[p+1];i++){int j=adj[i];if(broken[edge[i]])continue;
                if(j==b || marks[j]==-stamp){found=true;break;}
                if(marks[j]==stamp)continue;
                marks[j]=stamp;queue[end++]=j;if(end==192)break;
            }
        }
        if(!found)return 0;
    }
    return 1;
}
