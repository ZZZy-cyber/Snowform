// Exact BFS on an induced native-material graph, preserving the input candidate order.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
extern "C" int local_component(int n,const int32_t* row,const int32_t* col,
                    int seed,const int32_t* use,int m,uint8_t* selected) {
    static thread_local std::vector<int> membership,visited,queue;
    static thread_local int generation=0;
    if(static_cast<int>(membership.size())!=n || generation==std::numeric_limits<int>::max()){
        membership.assign(n,0);visited.assign(n,0);generation=0;
    }
    ++generation;
    for(int k=0;k<m;k++)membership[use[k]]=generation;
    if(membership[seed]!=generation) return 0;
    queue.clear();queue.push_back(seed);visited[seed]=generation;
    for(std::size_t k=0;k<queue.size();++k){
        const int i=queue[k];
        for(int j=row[i];j<row[i+1];++j){
            const int other=col[j];
            if(membership[other]==generation && visited[other]!=generation){
                visited[other]=generation;queue.push_back(other);
            }
        }
    }
    for(int k=0;k<m;k++)selected[k]=visited[use[k]]==generation;
    return static_cast<int>(queue.size());
}
