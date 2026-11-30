"""Conservative free-boundary reconstruction on the frozen thin ice sheet. SI units."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from basis_front import reconstruct_footprint
from support import settle_sheets


def twice_area(a, b, c):
    u, v = b - a, c - a
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def edge_table(tri, n):
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    a, b = edges.T.astype(np.int64)
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    return edges, keys


def inspect_mesh(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals2 = np.cross(b-a, c-a)
    # Stable even for minute facets far from the coordinate origin.
    vol = np.einsum('ij,ij->i', a, normals2).sum()/6.
    edges, key = edge_table(faces, len(vertices))
    order = np.argsort(key, kind='stable')
    k = key[order]
    starts = np.r_[0, 1+np.flatnonzero(k[1:] != k[:-1])]
    n = np.diff(np.r_[starts,len(k)])
    sign = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    winding = np.add.reduceat(sign[order], starts)
    return dict(mesh_volume_m3=float(vol), nonmanifold_edges=int((n != 2).sum()),
                incorrectly_oriented_edges=int(np.count_nonzero(winding)),
                zero_area_faces=int((np.linalg.norm(normals2, axis=1) == 0).sum()))


def separate_tangent_lips(mesh):
    """Give the two ice sectors at an exact zero-volume tangency distinct edges.

    Split exactly at the shared edge midpoint in each incident material sector.
    This leaves both location and signed volume unchanged. Such measure-zero
    contacts can arise when a pore ends exactly on the footprint ablation front.
    """
    v,f=mesh['vertices_m'],mesh['triangles']
    e,key=edge_table(f,len(v))
    u,counts=np.unique(key,return_counts=True)
    unusual=u[counts>2]
    if not len(unusual):
        return mesh,0
    new_v=[]
    source=list()
    inserted={}
    for k in unusual:
        ia,ib=divmod(int(k),len(v))
        mid=.5*(v[ia]+v[ib])
        adj=np.flatnonzero(key==k)
        ordered=[]
        axis=v[ib]-v[ia]
        axis=axis/np.linalg.norm(axis)
        ortho=np.eye(3)[np.argmin(abs(axis))]
        basis=np.cross(axis,ortho)
        perp=np.cross(axis,basis)
        for ei in adj:
            j=int(ei%len(f))
            third=f[j][(f[j]!=ia)&(f[j]!=ib)][0]
            delta=v[third]-mid
            ordered.append((np.arctan2(delta@perp,delta@basis),j,int(e[ei,0])==ib))
        ordered.sort()
        for i,(_,first,is_start) in enumerate(ordered):
            if not is_start: continue
            _,second,is_start=ordered[(i+1)%len(ordered)]
            if is_start:
                raise RuntimeError('Overlapping material around a tangent lip')
            new_id=len(v)+len(new_v)
            new_v.append(mid);source.append(mesh['source_node'][ia])
            inserted.setdefault(first,{})[(ia,ib)]=new_id
            inserted.setdefault(second,{})[(ia,ib)]=new_id
    changed=np.array(list(inserted.keys()))
    keep=np.ones(len(f),bool);keep[changed]=False
    pieces=[];owners=[]
    for j,mids in inserted.items():
        poly=[]
        for a,b in zip(f[j],np.roll(f[j],-1)):
            poly.append(a)
            idx=mids.get((min(a,b),max(a,b)))
            if idx is not None: poly.append(idx)
        ci=len(v)+len(new_v)
        new_v.append(v[f[j]].mean(axis=0));source.append(mesh['source_node'][f[j,0]])
        for a,b in zip(poly,np.roll(poly,-1)):
            pieces.append([a,b,ci]);owners.append(j)
    return dict(vertices_m=np.vstack([v,new_v]),triangles=np.vstack([f[keep],np.asarray(pieces,'i4')]),
                source_node=np.r_[mesh['source_node'],np.asarray(source,'i4')],
                surface_cell=np.r_[mesh['surface_cell'][keep],mesh['surface_cell'][owners]],
                air_pocket_id=np.r_[mesh['air_pocket_id'][keep],mesh['air_pocket_id'][owners]]),len(unusual)


def split_on_layer_interface(rows, depth, triangles, owners, used, phi, n_original):
    """Insert the true zero contour before applying max(ice depth, 0) to a skin.

    Without this cut a pair of roof remnants may touch along a spurious edge,
    producing four incident triangles exactly as a pore opens to the outside.
    """
    phi = np.where(np.abs(phi)<1e-13,0.,phi)
    samples = phi[triangles]
    crossing = (samples.min(1)<0) & (samples.max(1)>0)
    if not crossing.any():
        return rows,depth,triangles,owners,used
    old = triangles[crossing]
    n = len(rows)
    edges, keys = edge_table(old,n)
    mask = np.sign(phi[edges[:,0]])*np.sign(phi[edges[:,1]])<0
    ids, indices = np.unique(keys[mask],return_index=True)
    a, b = edges[mask][indices].T
    q = phi[a]/(phi[a]-phi[b])
    new = {int(k):int(n+i) for i,k in enumerate(ids)}
    polys = []
    ancestor = []
    for tri, own in zip(old,owners[crossing]):
        sides = [[],[]]
        for a0,b0 in zip(tri, np.roll(tri,-1)):
            a0,b0=int(a0),int(b0)
            if phi[a0]>=0:
                sides[0].append(a0)
            if phi[a0]<=0:
                sides[1].append(a0)
            k = min(a0,b0)*n+max(a0,b0)
            if k in new:
                sides[0].append(new[k])
                sides[1].append(new[k])
        for poly in sides:
            for j in range(1,len(poly)-1):
                polys.append([poly[0],poly[j],poly[j+1]])
                ancestor.append(own)
    return (np.vstack([rows,rows[a]+q[:,None]*(rows[b]-rows[a])]),
            np.r_[depth,depth[a]+q*(depth[b]-depth[a])],
            np.vstack([triangles[~crossing],np.array(polys,dtype='i4')]),
            np.r_[owners[~crossing],ancestor], np.r_[used,np.full(len(a),n_original)])


class Crystal:
    def __init__(self, baseline):
        cells = np.load(Path(baseline)/'cache/cells.npz')
        self.tri = cells['tri_xy']
        self.xy = cells['xy_m']
        self.n = len(self.xy)
        self.tree = cKDTree(self.xy)
        self.base = np.column_stack([self.xy, cells['bottom_m'],cells['void_bottom_m'],
                                     cells['void_top_m'], cells['top_m']])
        self.h0 = self.base[:,5]-self.base[:,2]-(self.base[:,4]-self.base[:,3])
        self.area = cells['projected_area_m2']
        self.v0 = cells['volume_m3'].sum()
        self.original = np.load(Path(baseline)/'geometry/crystal.npz')
        self.pocket = np.zeros(len(self.tri), np.int16)
        tags = self.original['air_pocket_id']
        named = tags > 0
        self.pocket[self.original['surface_cell'][named]] = tags[named]
        e, k = edge_table(self.tri, self.n)
        self.unique_edges = e[np.unique(k, return_index=True)[1]]

    def pristine(self):
        v = self.original['vertices_m']
        n = self.n
        source = np.r_[np.arange(n), np.arange(n), self.tree.query(v[2*n:, :2])[1]]
        mesh = dict(vertices_m=v, triangles=self.original['triangles'].astype('i4'),
                    surface_cell=self.original['surface_cell'],
                    air_pocket_id=self.original['air_pocket_id'].astype('i2'),
                    source_node=source.astype('i4'))
        return mesh, dict(detached_skins_on_ice=0,max_skin_settling_um=0.,tangent_lip_edges=0,projected_area_m2=float(self.area.sum()), live_projected_components=1,
                          secondary_volume_fraction=0., max_settling_um=0., opened_pockets=0,
                          cut_cell_count=0, cut_mass_share=0., max_local_volume_error_m3=0.,
                          max_cut_crown_above_original_um=0.)

    def reconstruct(self, fraction, exposure=None):
        if np.min(fraction) < -1e-12 or np.max(fraction)>1+1e-12:
            raise ValueError('ice fraction out of bounds')
        fraction = np.clip(fraction,0,1)
        h = fraction*self.h0
        if np.array_equal(h,self.h0):
            return self.pristine()
        if exposure is None:
            raise ValueError('Neighborhood exposure history required after melting')
        rows,depth,t,own,cut,cutvol,above,used = reconstruct_footprint(self,fraction,exposure)
        for roof_side in (True,False):
            gross = rows[:,5]-rows[:,2]
            half_lost = .5*(gross-(rows[:,4]-rows[:,3])-depth)
            pore_height_in_ice = rows[:,3]-rows[:,2]
            signed_depth = (half_lost+depth-pore_height_in_ice if roof_side
                            else pore_height_in_ice-half_lost)
            rows,depth,t,own,used = split_on_layer_interface(
                rows,depth,t,own,used,signed_depth,self.n)
        count = len(rows)
        xy, bed, vlo, vhi, top = rows[:,:2], rows[:,2], rows[:,3], rows[:,4], rows[:,5]
        gap = vhi-vlo
        base_depth = top-bed-gap
        lower0 = vlo-bed
        start = .5*(base_depth-depth)
        end = start+depth
        # Two material bands in a depth coordinate from which initial trapped
        # air is excluded. An ablation front can reach either air interface.
        floor = np.minimum(end,lower0) - np.minimum(start,lower0)
        roof = depth-floor
        floor = np.maximum(floor,0)
        floor = np.where(floor < 1e-14,0,np.where(roof < 1e-14,depth,floor))
        roof = depth-floor
        floor_lo = bed + np.minimum(start,lower0)
        floor_hi = floor_lo+floor
        roof_lo = vhi + np.maximum(start-lower0,0)
        # In columns outside the pores, the layers always meet: using one
        # shared floating-point value also avoids microscopic numerical seams.
        inside = gap > 1e-15
        roof_lo = np.where(inside, roof_lo, floor_hi)
        roof_hi = roof_lo+roof
        A = .5*twice_area(xy[t[:,0]],xy[t[:,1]],xy[t[:,2]])
        vol = A*depth[t].mean(axis=1)
        target = self.area*h[self.tri].mean(axis=1)
        err = np.bincount(own, weights=vol, minlength=len(self.tri))-target
        # Connected projected pieces settle rigidly to tangency with an ideal
        # rough support matched to the original underside. No mass is culled.
        e = np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]))
        graph = coo_matrix((np.ones(len(e),bool),(e[:,0],e[:,1])),shape=(count,count))
        ncomp, labels = connected_components(graph,directed=False)
        volumes = np.bincount(labels[t[:,0]],weights=vol,minlength=ncomp)
        lowest = np.where(floor>0, floor_lo,roof_lo)
        offset = np.full(ncomp,np.inf)
        np.minimum.at(offset, labels, lowest-bed)
        offset = np.maximum(offset,0)
        zs = np.array([floor_lo,floor_hi,roof_lo,roof_hi])-offset[labels]
        index = np.arange(4*count).reshape(4,count)
        index[1] = np.where(floor==0,index[0],index[1])
        index[2] = np.where(~inside,index[1],index[2])
        index[3] = np.where(roof==0,index[2],index[3])
        f, owner, pore = [], [], []
        def emit(faces,owners,pockets=None):
            keep=(faces[:,0]!=faces[:,1]) & (faces[:,1]!=faces[:,2]) & (faces[:,2]!=faces[:,0])
            f.append(faces[keep]); owner.append(owners[keep])
            pore.append(np.zeros(keep.sum(),'i2') if pockets is None else pockets[keep])
        ft, rt, hole = np.any(floor[t]>0,axis=1),np.any(roof[t]>0,axis=1),np.any(inside[t],axis=1)
        emit(index[0,t[ft]][:,::-1],own[ft])
        emit(index[3,t[rt]],own[rt])
        boundary = ft & (~rt | hole)
        emit(index[1,t[boundary]],own[boundary],np.where(hole[boundary],self.pocket[own[boundary]],0))
        boundary = rt & (~ft | hole)
        emit(index[2,t[boundary]][:,::-1],own[boundary],np.where(hole[boundary],self.pocket[own[boundary]],0))
        ed, key = edge_table(t,count)
        _, idx, incid = np.unique(key,return_index=True,return_counts=True)
        idx = idx[incid==1]
        a,b = ed[idx].T
        for level in (0,2):
            la,lb,ua,ub = index[level,a],index[level,b],index[level+1,a],index[level+1,b]
            emit(np.column_stack([la,lb,ub]),own[idx%len(t)])
            emit(np.column_stack([la,ub,ua]),own[idx%len(t)])
        faces = np.vstack(f)
        used3, inv3 = np.unique(faces,return_inverse=True)
        planar = used3%count
        original_nodes = used[planar]
        supplemental = original_nodes >= self.n
        original_nodes[supplemental] = self.tree.query(xy[planar[supplemental]])[1]
        vertices = np.column_stack([xy[planar],zs.ravel()[used3]])
        # Flag a pocket after an upper or lower skin has actually been removed.
        opened = np.unique(self.pocket[own[hole & (~ft | ~rt)]])
        mesh = dict(vertices_m=vertices, triangles=inv3.reshape(-1,3).astype('i4'),
                    source_node=original_nodes.astype('i4'), surface_cell=np.concatenate(owner).astype('i4'),
                    air_pocket_id=np.concatenate(pore).astype('i2'))
        mesh,tangencies=separate_tangent_lips(mesh)
        skin_contacts=settle_sheets(mesh,self)
        return mesh, dict(detached_skins_on_ice=sum(x['support']=='ice' for x in skin_contacts),
                          max_skin_settling_um=max((x['drop_um'] for x in skin_contacts),default=0.),
                          tangent_lip_edges=tangencies,projected_area_m2=float(A.sum()), live_projected_components=int(ncomp),
                          secondary_volume_fraction=float(max(0,1-volumes.max()/vol.sum())),
                          max_settling_um=float(offset.max()*1e6),opened_pockets=int((opened>0).sum()),
                          cut_cell_count=int(cut),cut_mass_share=float(cutvol/vol.sum()),
                          max_local_volume_error_m3=float(np.abs(err).max()),
                          max_cut_crown_above_original_um=float(above*1e6))
