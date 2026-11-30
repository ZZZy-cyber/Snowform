"""Generate a CUDA-callable copy of the pinned scalar constitutive and sole geometry algebra."""
from pathlib import Path
import sys
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SPECTRAL=ROOT/'materials/spectral'

def generate(dest):
    dest.mkdir(parents=True,exist_ok=True)
    mat=(SPECTRAL/'stage28_material.hpp').read_text()
    pore=(SPECTRAL/'slope_q26_volume.hpp').read_text()
    grid=(ROOT/'stage28_grid.cpp').read_text()
    def names(src):
        src=re.sub(r'std::(max_element|copy_n|max|min|copy)\b',r'sf_tensor::\1',src)
        return src.replace('std::','cuda::std::')
    def port(src):
        src='\n'.join(line for line in src.splitlines() if not line.startswith(('#pragma','#include')))
        src=re.sub(r'\binline ', '__device__ inline ',src)
        return names(src)
    def between(src,left,right):
        return src[src.index(left):src.index(right)]
    # libcu++ 12.8 has the standard device arithmetic and array implementation.
    mat=mat.replace('std::sort(sorted.begin(),sorted.end());','for(int i=0;i<2;++i)for(int j=i+1;j<3;++j)if(sorted[i]>sorted[j]){double v=sorted[i];sorted[i]=sorted[j];sorted[j]=v;}')
    header='#pragma once\n#include "tensor_ops.cuh"\n'
    (dest/'tensor_ops.cuh').write_bytes((HERE/'tensor_ops.cuh').read_bytes())
    (dest/'material.cuh').write_text(header+port(pore)+'\n'+port(mat)+'\n')
    vec=between(grid,'struct V {','struct Weight')
    sole=between(grid,'struct Sole {','struct Grid {')
    functions=r'^(\s*)(?=(?:double&?|V&?|bool|void)\s+(?:operator|dot\(|cross\(|norm\(|rd\(|wr\(|mv\(|col\(|det\(|frob\(|moments\(|advanceF\(|linear_world\(|local\(|sample\())'
    geometry=re.sub(functions,r'\1__device__ ',vec+sole,flags=re.M)
    (dest/'kinematics.cuh').write_text(header+names(geometry))

if __name__=='__main__':
    generate(Path(sys.argv[1]))

