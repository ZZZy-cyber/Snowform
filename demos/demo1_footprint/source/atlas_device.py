"""Exact reference graph updates on CUDA, sharing the host atlas's irreversible edge ledger."""
import numpy as np
import torch

from device import I, P, tensor


class DeviceGraph:
    def __init__(self, kernels, owner):
        self.k = kernels
        self.count = len(owner.X)
        self.edges = tensor(owner.edges)
        self.cut = tensor(owner.broken.astype('u1'))
        for name, sig in [('atlas_union', [I]+[P]*4), ('atlas_roots',[I,P,P]),
                          ('atlas_disks',[I,I]+[P]*9)]:
            fn = getattr(kernels.dll, name+'_gpu')
            fn.argtypes, fn.restype = sig, I

    def mark(self, fresh):
        if len(fresh):
            self.cut[tensor(np.asarray(fresh,'i8'))] = 1

    def roots(self, failed=None):
        parent=torch.arange(self.count,device=self.cut.device,dtype=torch.int32)
        roots=torch.empty_like(parent)
        self.k.call('atlas_union',len(self.edges),self.edges,self.cut,failed,parent)
        self.k.call('atlas_roots',self.count,parent,roots)
        return roots

    def disk_keys(self, owner, start, stop):
        """Return all newly occluded 5 mm reference pairs for the dual branch disks."""
        cache=getattr(self,'disk_cache',None)
        if cache is not None and cache[:2]==(start,stop):return cache[2]
        if not hasattr(self,'X'):self.X=tensor(owner.X)
        failed=tensor(owner.first>=0)
        output=[]
        from stage28_topology import disk_hits
        from scipy.spatial import cKDTree
        def batch(disks,regions):
            sizes=np.asarray([len(z) for z in regions],dtype='i8')
            capacity=int(np.sum(sizes*(sizes-1)//2))
            if not capacity:return
            if capacity>1800000 and len(regions)>1:
                mid=len(regions)//2
                batch(disks[:mid],regions[:mid]);batch(disks[mid:],regions[mid:]);return
            ids=np.concatenate(regions).astype('i4')
            faces=np.repeat(np.arange(len(regions),dtype='i4'),sizes)
            dev=self.cut.device
            keys=torch.empty(capacity,device=dev,dtype=torch.int64)
            amb=torch.empty((capacity,2),device=dev,dtype=torch.int32)
            counts=torch.zeros(2,device=dev,dtype=torch.int32)
            self.k.call('atlas_disks',len(ids),self.count,tensor(faces),tensor(sizes.cumsum().astype('i4')),
                        tensor(ids),self.X,tensor(disks),failed,keys,amb,counts)
            n,m=counts.cpu().tolist()
            output.append(keys[:n].cpu().numpy())
            if m:
                left,right=amb[:m].cpu().numpy().T
                for f in np.unique(faces[left]):
                    choose=(faces[left]==f)
                    # Exactly the legacy distance test and disk arithmetic on numerical ties.
                    region=np.asarray(regions[f])
                    ab=cKDTree(owner.X[region]).query_pairs(.005,output_type='ndarray')
                    a,b=region[ab].T
                    sel=(owner.first[a]>=0)|(owner.first[b]>=0)
                    a,b=a[sel],b[sel]
                    ix,_=disk_hits(owner.X[a],owner.X[b],disks[f,:3],disks[f,3:6],disks[f,6])
                    valid=np.minimum(a[ix],b[ix]).astype('i8')*self.count+np.maximum(a[ix],b[ix])
                    u,v=ids[left[choose]],ids[right[choose]]
                    wanted=np.minimum(u,v).astype('i8')*self.count+np.maximum(u,v)
                    output.append(np.intersect1d(valid,wanted))
        for lo in range(start,stop,40):
            items=owner.extra[lo:min(lo+40,stop)]
            disks=np.array([np.r_[c,n,r] for c,n,r,_,_ in items])
            regions=owner.tree.query_ball_point(disks[:,:3],disks[:,6]+.005000000001)
            batch(disks,regions)
        result=np.unique(np.concatenate(output)) if output else np.empty(0,'i8')
        self.disk_cache=start,stop,result
        return result

    def components_after_cuts(self, fresh):
        if not len(fresh):return None
        ix=tensor(np.asarray(fresh,'i8'))
        self.cut[ix]=1
        roots=self.roots()
        endpoints=self.edges[ix].long()
        if torch.all(roots[endpoints[:,0]]==roots[endpoints[:,1]]).item():return None
        return roots.cpu().numpy()

    def bulk_domains(self, owner, done, x):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        cached=getattr(owner,'_domain_state',None)
        if cached is not None and cached[1]==owner.revision and cached[2] is None and np.array_equal(cached[0],done):
            return None
        failed=tensor(done)
        roots=self.roots(failed)
        healthy=torch.nonzero(~failed).flatten()
        sizes=torch.bincount(roots[healthy].long(),minlength=self.count)
        labels=torch.nonzero(sizes>=4).flatten()
        result=None
        if len(labels)>=2:
            # Keep the native affine-rank witness and scipy's geodesic tie order.
            # Healthy singletons/lines cannot seed another load-bearing domain.
            labs=roots.cpu().numpy()
            live=~done
            for tag in labels.cpu().numpy():
                pos=owner.X[live & (labs==tag)]
                if np.linalg.matrix_rank(pos-pos[0])<3:sizes[tag]=0
            anchors=healthy[sizes[roots[healthy].long()]>=4].cpu().numpy()
            if len(np.unique(labs[anchors]))>=2:
                e=owner.edges[~owner.broken]
                row=np.r_[e[:,0],e[:,1]];col=np.r_[e[:,1],e[:,0]]
                weight=np.linalg.norm(x[row]-x[col],axis=1)
                graph=csr_matrix((weight,(row,col)),shape=(self.count,self.count))
                dist,_,src=dijkstra(graph,directed=False,indices=anchors,min_only=True,return_predecessors=True)
                valid=src>=0;src=np.maximum(src,0)
                result=(dist,src,valid,labs[src])
        owner._domain_state=done.copy(),owner.revision,result
        return result


def relabel(owner, roots, time=None):
    # Components only split. The largest child keeps the old ID; the original
    # first-material-point ordering breaks equal-mass ties deterministically.
    labels=owner.component
    for parent in np.unique(labels):
        ids=np.flatnonzero(labels==parent)
        children, inverse=np.unique(roots[ids],return_inverse=True)
        if len(children)<2:continue
        mass=owner.mass if time is not None else owner.parent.mass
        weights=np.bincount(inverse,weights=mass[ids])
        keep=np.argmax(weights)
        new=[]
        for j in range(len(children)):
            if j==keep:
                new.append(int(parent))
            else:
                attr='next_id' if time is not None else 'next_component'
                label=getattr(owner,attr)
                labels[ids[inverse==j]]=label
                setattr(owner,attr,label+1)
                new.append(int(label))
        if time is not None:
            owner.lineage.append(dict(time_s=float(time),parent=int(parent),children=new,masses=weights.tolist()))


def attach(p,k):
    if not hasattr(p.band,'device_graph'):
        p.band.device_graph=DeviceGraph(k,p.band)
        p.net.device_graph=DeviceGraph(k,p.net)

