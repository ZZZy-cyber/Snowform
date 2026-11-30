"""SI material-space ice surface and explicit, disjoint air ellipsoids."""
import numpy as np
from itertools import product
from collections import defaultdict


def _original_surface(n=42):
    points, faces, lookup = [], [], {}
    def vertex(index):
        key = tuple(index)
        if key not in lookup:
            lookup[key] = len(points)
            p = np.array(index) / n * .025
            # Closest point on an inset cube, followed by a spherical fillet.
            core = np.clip(p, -.024, .024)
            normal = p - core
            normal /= np.linalg.norm(normal)
            relief = .00016 * np.sin(p @ [145, 64, 92]) * np.cos(p @ [82, -117, 69])
            points.append(core + normal * (.001 + relief))
        return lookup[key]
    for axis, sign in product(range(3), (-1, 1)):
        grid = {}
        for i,j in product(range(-n,n+1), repeat=2):
            index = [0]*3
            index[axis],index[(axis+1)%3],index[(axis+2)%3] = sign*n,i,j
            grid[i,j] = vertex(index)
        for i,j in product(range(-n,n), repeat=2):
            a,b,c,d = [grid[k] for k in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))]
            faces.extend([(a,b,c),(a,c,d)] if sign==1 else [(a,c,b),(a,d,c)])
    return np.array(points), np.array(faces)


def _original_bubbles(seed=611):
    rng = np.random.default_rng(seed)
    centers, radii, axes = [], [], []
    buckets = defaultdict(list)
    for _ in range(5200):
        z = rng.normal(.001,.010)
        x = rng.normal(.003 + .003*np.sin(140*z),.006)
        y = rng.normal(-.003 + .24*z + .0015*np.sin(550*x),.006)
        center = np.array([x,y,z])
        r = rng.uniform(.00005,.00035)
        length = r*rng.uniform(2,5)
        if max(abs(center))+length > .021:
            continue
        key = np.floor(center/.0035).astype(int)
        neighbors = [idx for offset in product((-1,0,1),repeat=3)
                     for idx in buckets.get(tuple(key+offset),())]
        if any(np.linalg.norm(center-centers[j]) < length+radii[j][2] for j in neighbors):
            continue
        direction = np.array([.23+.3*np.sin(y*130), .19+.25*np.sin(z*145),1])+rng.normal(0,.055,3)
        buckets[tuple(key)].append(len(centers))
        centers.append(center)
        radii.append([r,r,length])
        axes.append(direction/np.linalg.norm(direction))
    # A narrow late-freezing band reaches a shallow patch on the lower face.
    # Move selected core pockets without changing the pore inventory or ice mass.
    for j in range(18):
        centers[j]=np.array([-.014+j*.0016,-.008+.00035*np.sin(j),-.0237+.00022*np.cos(j)])
        if centers[j][2]-radii[j][2] < -.0249: centers[j][2]=-.0249+radii[j][2]
    return tuple(map(np.array,(centers,radii,axes)))


def volume(v,f):
    a,b,c=v[f].transpose(1,0,2)
    return np.sum(a*np.cross(b,c))/6

from functools import lru_cache
from configuration import CHIPPED,CHISELED

# Off-axis fracture planes bound a small three-facet spall at the upper front corner.
FACETS=np.array([[1.,-.73,.90],[.72,-1.19,.76],[1.08,-.55,1.24]])
FACETS/=np.linalg.norm(FACETS,axis=1)[:,None]
CUT=FACETS@np.array([.025,-.025,.025])-np.array([.0044,.0038,.00365])

SHEAR=np.array([[1.,0.,0.],[0.,1.,0.],[.060,.025,1.]])
INVERSE=np.linalg.inv(SHEAR)

def chipped_vertices(v):
    dot=v@FACETS.T
    ratios=np.divide(CUT,dot,out=np.full_like(dot,np.inf),where=dot>0)
    return (v*np.minimum(1,ratios.min(axis=1))[:,None])@SHEAR.T

@lru_cache(maxsize=1)
def mass_properties():
    v,f=_original_surface()
    if CHIPPED:v=chipped_vertices(v)
    if CHISELED:
        from chisel import carve
        v,f=carve(v,f,SHEAR)
    a,b,c=v[f].transpose(1,0,2)
    dv=np.einsum('ij,ij->i',a,np.cross(b,c))/6
    total=a+b+c
    moment=(dv[:,None]*total).sum(0)/4
    second=sum(np.einsum('n,ni,nj->ij',dv,u,u) for u in (a,b,c,total))/20
    pos,r,axis=_original_bubbles()
    if CHIPPED:pos=pos@SHEAR.T
    cavity=4*np.pi*np.prod(r,axis=1)/3
    vol=dv.sum()-cavity.sum()
    com=(moment-cavity@pos)/vol
    cov=r[:,0,None,None]**2*np.eye(3)+(r[:,2]**2-r[:,0]**2)[:,None,None]*axis[:,:,None]*axis[:,None,:]
    second-=np.einsum('n,ni,nj->ij',cavity,pos,pos)+np.einsum('n,nij->ij',cavity,cov)/5+vol*np.outer(com,com)
    inertia=917*(np.eye(3)*np.trace(second)-second)
    return com,inertia

def surface(n=42):
    v,f=_original_surface(n)
    if CHIPPED:v=chipped_vertices(v)
    if CHISELED:
        from chisel import carve
        v,f=carve(v,f,SHEAR)
    return (v-mass_properties()[0] if CHIPPED else v),f

def bubbles(seed=611):
    c,r,a=_original_bubbles(seed)
    return (c@SHEAR.T-mass_properties()[0] if CHIPPED else c),r,a

def specimen_distance(x):
    com=mass_properties()[0] if CHIPPED else 0
    p=(x+com)@INVERSE.T if CHIPPED else x
    d=np.abs(p)-.024
    phi=np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)-.001
    phi-=.00016*np.sin(p@[145,64,92])*np.cos(p@[82,-117,69])
    if CHIPPED:phi=np.maximum(phi,np.max(p@FACETS.T-CUT,axis=-1))
    if CHISELED:
        from chisel import distance
        phi=np.maximum(phi,distance(p))
    return phi
