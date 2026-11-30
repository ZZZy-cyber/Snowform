"""Build shared wet contacts and outward free surfaces directly from native ice faces."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from surface import edge_table


class Builder:
    def __init__(self):
        self.vertex=[];self.na=0;self.air=[];self.contact=[];self.native=[];self.kind=[];self.source=[]

    def verts(self,p):
        ids=np.arange(len(p),dtype='i4')+self.na
        self.na+=len(p);self.vertex.append(np.asarray(p,'f8'))
        return ids

    def faces(self,tri,parent,kind,wet=None):
        tri=np.asarray(tri,dtype='i4').reshape(-1,3)
        keep=(tri[:,0]!=tri[:,1])&(tri[:,1]!=tri[:,2])&(tri[:,0]!=tri[:,2])
        if wet is None:
            self.air.append(tri[keep])
            self.source.append(np.broadcast_to(parent,(len(tri),))[keep].astype('i4'))
            self.kind.append(np.broadcast_to(kind,(len(tri),))[keep].astype('i1'))
        else:
            self.contact.append(tri[keep]);self.native.append(np.asarray(wet)[keep].astype('i4'))

    def finish(self,nf):
        v=np.vstack(self.vertex) if self.vertex else np.empty((0,3))
        air=np.vstack(self.air) if self.air else np.empty((0,3),'i4')
        contact=np.vstack(self.contact) if self.contact else np.empty((0,3),'i4')
        native=np.concatenate(self.native) if self.native else np.array([],'i4')
        kind=np.concatenate(self.kind) if self.kind else np.array([],'i1')
        src=np.concatenate(self.source) if self.source else np.array([],'i4')
        mask=np.zeros(nf,bool);mask[native]=True
        both=np.vstack([air,contact]);used=np.unique(both)
        ix=np.zeros(len(v),'i4');ix[used]=np.arange(len(used),dtype='i4')
        air,contact=ix[air],ix[contact];v=v[used]
        both=np.vstack([air,contact]);nv=len(v)
        if nv:
            G=sparse.coo_matrix((np.ones(len(both)*2,bool),(np.r_[both[:,0],both[:,1]],np.r_[both[:,1],both[:,2]])),shape=(nv,nv))
            nc,label=connected_components(G,directed=False)
            cc=label[air[:,0]].astype('i4')
        else:cc=np.empty(0,'i4');nc=0
        return dict(water_vertices_m=v,water_triangles_air=air,water_triangles_ice=contact,
                    contact_ice_face=native,ice_wet=mask,air_kind=kind,air_source_cell=src,air_component=cc),int(nc)


def add_layer(out,layer,owner,skip_rim=None):
    f=layer.tri;h=layer.h.copy()
    if not np.any(h):return
    # A vertex on a finite wet triangle has a positive outer interface even
    # when its original nodal storage was dry. The 1 pm floor resolves the
    # mesh contact line; its tiny mass is charged to the same attached coat.
    # The wet/dry footprint is selected before extension, never flooded.
    live=np.any(h[f]>1e-14,axis=1)
    if not np.any(live):
        live=np.any(f==np.argmax(h),axis=1)
    orig_wet=f[live];native=layer.faces[live]
    wet_nodes=np.unique(orig_wet)
    warea=np.bincount(orig_wet.ravel(),weights=np.repeat(layer.A[live]/3,3),minlength=len(h))
    h[wet_nodes]=np.maximum(h[wet_nodes],1e-12)
    h*=float(layer.h@layer.area)/float(h@warea)
    # Separate disconnected incident triangle fans at a pinched projected
    # footprint vertex. Each closed film lobe then has its own boundary edge.
    wet=orig_wet.copy()
    ed,keys=edge_table(wet,len(h));_,first,cnt=np.unique(keys,return_index=True,return_counts=True)
    if np.any(cnt>2):raise ValueError('branched planar support')
    contour=ed[first[cnt==1]]
    degree=np.bincount(contour.ravel(),minlength=len(h))
    source_of=np.arange(len(h),dtype='i4').tolist()
    for vert in np.flatnonzero(degree>2):
        loc=np.flatnonzero(np.any(orig_wet==vert,axis=1))
        incident=orig_wet[loc]
        others=incident[incident!=vert].reshape(-1,2)
        neighbors={}
        for j,pair in enumerate(others):
            for x in pair: neighbors.setdefault(int(x),[]).append(j)
        pending=set(range(len(loc)))
        g=0
        while pending:
            work=[pending.pop()]
            component=[]
            while work:
                here=work.pop();component.append(here)
                for x in others[here]:
                    for nxt in neighbors[int(x)]:
                        if nxt in pending: pending.remove(nxt);work.append(nxt)
            if g:
                new=len(source_of);source_of.append(vert)
                for ix in loc[component]: wet[ix,orig_wet[ix]==vert]=new
            g+=1
    source_of=np.array(source_of,dtype='i4')
    p=layer.p[source_of];outer=p.copy()
    outer[:,2]+=layer.sign*h[source_of]
    inner_id=out.verts(p);outer_id=out.verts(outer)
    layer.inner_id=inner_id;layer.outer_id=outer_id
    net=layer.pool_depth[orig_wet].sum(1);film=layer.film_depth[orig_wet].sum(1)
    kinds=np.where(net>film,2,1)
    out.faces(outer_id[wet],owner[native],kinds)
    out.faces(inner_id[wet][:,::-1],None,None,native)
    edges,keys=edge_table(wet,len(source_of))
    _,first,count=np.unique(keys,return_index=True,return_counts=True)
    ix=first[count==1];a,b=edges[ix].T
    if skip_rim is not None:
        # Physical film boundaries associated with a solved external collar.
        ca,cb=source_of[a],source_of[b]
        key=np.minimum(ca,cb).astype('i8')*len(h)+np.maximum(ca,cb)
        active=~np.isin(key,skip_rim);a,b,ix=a[active],b[active],ix[active]
    native_face=native[ix%len(wet)]
    typ=kinds[ix%len(wet)]
    out.faces(np.column_stack([inner_id[a],inner_id[b],outer_id[b]]),owner[native_face],typ)
    out.faces(np.column_stack([inner_id[a],outer_id[b],outer_id[a]]),owner[native_face],typ)
    layer.effective_h=h


def metrics(mesh):
    v=mesh['water_vertices_m'];air=mesh['water_triangles_air'];wet=mesh['water_triangles_ice']
    f=np.vstack([air,wet])
    if not len(f):return dict(mesh_volume_m3=0.,water_air_m2=0.,water_ice_m2=0.,nonmanifold_edges=0,
                               unmatched_oriented_edges=0,zero_area_faces=0,gravity_J=0.)
    p=v[f];av=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);A=np.linalg.norm(av,axis=1)/2
    vol=np.einsum('ij,ij->',p[:,0],av)/6
    z=p[:,:,2]
    # Exact divergence flux with Fz=z^2/2; upward shift changes potential by Mg dz.
    gpot=float(999.84*9.80665*np.sum(av[:,2]*(np.square(z.sum(1))+np.square(z).sum(1)))/48)
    e,k=edge_table(f,len(v));order=np.argsort(k);key=k[order];beg=np.r_[0,1+np.flatnonzero(key[1:]!=key[:-1])]
    val=np.diff(np.r_[beg,len(k)]);wind=np.where(e[:,0]<e[:,1],1,-1)
    return dict(mesh_volume_m3=float(vol),gravity_J=gpot,water_air_m2=float(A[:len(air)].sum()),water_ice_m2=float(A[len(air):].sum()),
                nonmanifold_edges=int((val!=2).sum()),unmatched_oriented_edges=int(np.count_nonzero(np.add.reduceat(wind[order],beg))),
                zero_area_faces=int((A==0).sum()))
