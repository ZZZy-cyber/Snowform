"""Share the accepted scalar force expressions between the legacy CPU and CUDA parallel traversal."""
from pathlib import Path

root=Path(__file__).parent
source=(root/'impact_kernel.cpp').read_text()
tail=(root/'transport_kernel.cpp').read_text()
def between(s,a,b):return s.split(a,1)[1].split(b,1)[0]
def math(s):
    return s.replace('std::min(','minimum(').replace('std::max(','maximum(').replace('std::clamp(','clip(').replace('std::copysign','copysign')
v='struct V {'+between(source,'struct V {','inline uint64_t')
v=v.replace('inline ','FN ')
geo='FN bool planeContact('+between(source,'inline bool planeContact(','struct B')
geo=geo.replace('int plane,V p,','V lo,V hi,int plane,V p,').replace(' const V lo=boardMin,hi=boardMax;','')
geo=geo.replace('static const V normals','const V normals').replace('auto id=std::min_element(face,face+6)-face;', 'int id=0;for(int k=1;k<6;k++)if(face[k]<face[id])id=k;')
interface=(root/'interface.hpp').read_text().replace('    void apply','    FN void apply')
bond='int a=b.a,'+between(source,'for(B& b:bonds){int a=b.a,','\n   }\n   bool rebuild')
bond=bond.replace('continue;', 'return;').replace('++brokenCount;', '++brokenCount;')
bond=bond.replace('couple(a,j,n,f,l*.5);','bondForce[e]=f;bondTorque[e]=cross(n,f)*(.5*l);')
wall='V n;double s;Patch'+between(source,'V n;double s;Patch','\n    }\n    v[i]+=')
wall=wall.replace('planeContact(plane,','planeContact(lo,hi,plane,')
roll='FN V rollImpulse('+between(tail,'    V rollImpulse(','    void advance')
(root/'scalar.inc').write_text(math(v+geo+'struct B {'+between(source,'struct B {','#include "interface.hpp"')+interface+roll.replace('roll*','.18*').replace('twist*','.07*')))
(root/'bond.inc').write_text(math(bond))
(root/'wall.inc').write_text(math(wall))

