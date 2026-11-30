"""Build and enlarge structured reference regions on CUDA. Files/launch extents are host metadata."""
import itertools
import math
import numpy as np
import torch
from device import tensor
from resident_fracture import ResidentPatch,pairs_key
from atlas_device import DeviceGraph

def indices(p,ids,reverse=False):
    if reverse:
        a=ids//(p.shape[1]*p.shape[2])+p.start[0]
        b=ids//p.shape[2]%p.shape[1]+p.start[1];c=ids%p.shape[2]+p.start[2]
        return (a*p.fullshape[1]+b)*p.fullshape[2]+c
    a=ids//(p.fullshape[1]*p.fullshape[2])-p.start[0]
    b=ids//p.fullshape[2]%p.fullshape[1]-p.start[1];c=ids%p.fullshape[2]-p.start[2]
    return (a*p.shape[1]+b)*p.shape[2]+c

def build(a,bounds):
    p=ResidentPatch.__new__(ResidentPatch)
    p.k=a.k;p.hp=a.hp;p.radius=.005;p.w=.00012
    p.start=tuple(bounds[0]);p.shape=tuple(y-x for x,y in zip(*bounds));p.fullshape=a.fullshape
    p.n=math.prod(p.shape);p.N=math.prod(p.fullshape)
    device=a.X.device
    idx=torch.arange(p.n,device=device)
    p.ids=indices(p,idx,True)
    p.retired=a.retired[p.ids] if getattr(a,'retired',None) is not None else None
    p.X=a.X[p.ids];p.half=a.half[p.ids];p.mass=a.mass[p.ids]
    p.xy=p.X.reshape(*p.shape,3)[:,:,0,:2];p.dz=2*p.half[:,2].reshape(p.shape)[:,:,0]
    p.pitch=a.pitch;p.pitch_value=a.pitch_value;p.dz_min=a.dz_min
    xx=idx//(p.shape[1]*p.shape[2]);yy=idx//p.shape[2]%p.shape[1];zz=idx%p.shape[2]
    xyz=(xx,yy,zz);collar=torch.zeros(p.n,dtype=torch.bool,device=device)
    for i,l in enumerate(xyz):
        if p.start[i]>0:collar|=l==0
        if bounds[1][i]<p.fullshape[i]:collar|=l==p.shape[i]-1
    p.collar=collar
    # xy spacing is uniform. Neighboring columns may have different dz, so
    # find each target column's z interval in world coordinates independently.
    edges=[];finite=[]
    r=max(.003,1.81*p.hp)
    bx,by=[math.ceil(r/d) for d in p.pitch_value];bz=math.ceil(r/p.dz_min)+1
    clearance=a.roof[p.ids//p.fullshape[2]]-p.X[:,2]
    for dx,dy in itertools.product(range(bx+1),range(-by,by+1)):
        if dx==0 and dy<0:continue
        if (dx*p.pitch_value[0])**2+(dy*p.pitch_value[1])**2>r*r*(1+1.e-12):continue
        x2=xx+dx;y2=yy+dy;nx,ny,nz=p.shape
        source=idx[(x2<nx)&(y2>=0)&(y2<ny)]
        destcol=x2[source]*ny+y2[source]
        z0=torch.round(p.X[source,2]/p.dz.reshape(-1)[destcol]-.5).long()-p.start[2]
        for delta in range(-bz,bz+1):
            z2=z0+delta;target=destcol*nz+z2;ok=(z2>=0)&(z2<nz)&(target>source)
            i,j=source[ok],target[ok]
            if p.retired is not None:
                live=~(p.retired[i]|p.retired[j]);i,j=i[live],j[live]
            dv=p.X[i]-p.X[j];d2=dv.square().sum(1)
            short=d2<=(1.81*p.hp)**2
            edges.append(torch.stack((i[short],j[short]),dim=1).int())
            keep=(d2<.003**2)&(torch.minimum(clearance[i],clearance[j])>a.curvature*dv[:,:2].square().sum(1)/8)
            finite.append(torch.stack((i[keep],j[keep]),dim=1).int())
    def graph(parts):
        obj=DeviceGraph.__new__(DeviceGraph);obj.k=p.k;obj.count=p.n
        obj.edges=torch.cat(parts);obj.cut=torch.zeros(len(obj.edges),device=device,dtype=torch.uint8)
        return obj
    from device import I,P
    for name,params in [('atlas_union',[I]+[P]*4),('atlas_roots',[I,P,P])]:
        fn=getattr(p.k.dll,name+'_gpu');fn.argtypes=params;fn.restype=I
    p.short=graph(edges);p.finite=graph(finite);p.e=p.short.edges;p.f=p.finite.edges
    p.edge_keys,p.order=torch.sort(pairs_key(*p.e.T,p.n));p.fkeys,p.forder=torch.sort(pairs_key(*p.f.T,p.n))
    p.maxhalf=0.
    for ab in p.e.split(1<<20):
        if len(ab):p.maxhalf=max(p.maxhalf,.5*float((p.X[ab[:,1].long()]-p.X[ab[:,0].long()]).norm(dim=1).max()))
    p.local_edge=p.lookup(p.edge_keys,p.order,pairs_key(*p.f.T,p.n)).int()
    A,B=p.e.long().T
    def continuation(a,b):
        valid=torch.ones_like(a,dtype=torch.bool)
        for l,limit in zip(xyz,p.shape):
            coord=2*l[a]-l[b];valid&=(coord>=0)&(coord<limit)
        return torch.where(valid,2*a-b,-1)
    p.behind=continuation(A,B);p.ahead=continuation(B,A)
    p.back=p.edgeid(A,p.behind);p.front=p.edgeid(B,p.ahead)
    point=p.X[:,0];edge=p.e[:,0];fedge=p.f[:,0]
    p.first=torch.full_like(point,-1.);p.locked=torch.zeros_like(p.X)
    p.begF=torch.eye(3,device=device,dtype=point.dtype).expand(p.n,3,3).clone()
    p.consumed=torch.zeros_like(point,dtype=torch.bool)
    p.face=point.new_zeros((len(edge),3));p.norm=torch.zeros_like(p.face)
    p.face_no=torch.full_like(edge,-1);p.branch=torch.full_like(edge,-1)
    p.cut_time=point.new_full(edge.shape,-1.);p.net_time=point.new_full(fedge.shape,-1.)
    p.comp=torch.zeros_like(idx,dtype=torch.int32);p.parent=torch.zeros_like(p.comp)
    p.parent_next=1;p.net_next=1
    p.centers=p.X[:0];p.ns=p.X[:0];p.radii=point[:0];p.facet_time=point[:0]
    p.sheets=edge[:0];p.source=edge[:0];p.atlas=[]
    p.extra=[p.X[:0],p.X[:0],point[:0],point[:0],idx[:0]]
    p.visibility=idx[:0];p.offsets={};p.refresh_masks()
    return p

def pack(p):
    if p is None:return {}
    done=torch.where(p.first>=0)[0];cut=torch.where(p.short.cut!=0)[0];finite=torch.where(p.finite.cut!=0)[0]
    counts=[len(k) for k,v in p.atlas]
    row=np.r_[0,np.cumsum(counts,dtype='i8')].astype('i8')
    return dict(at_resident=np.array([1],'i4'),at_bounds=np.array([p.start,np.add(p.start,p.shape)]),
        at_visibility=p.visibility,at_done=done,at_locked=p.locked[done],at_first=p.first[done],at_begF=p.begF[done],
        at_open_bonds=p.ids[p.e[getattr(p,'open_bonds',done[:0])].long()],
        at_consumed=torch.where(p.consumed)[0],at_cut=cut,at_face=p.face[cut],at_norm=p.norm[cut],at_time=p.cut_time[cut],
        at_number=p.face_no[cut],at_branch=p.branch[cut],at_centers=p.centers,at_normals=p.ns,at_radii=p.radii,
        at_times=p.facet_time,at_sources=p.source,at_sheets=p.sheets,at_row=row,
        at_keys=torch.cat([k for k,v in p.atlas]) if counts else p.ids[:0],
        at_values=torch.cat([v for k,v in p.atlas]) if counts else p.radii[:0],
        **{'at_extra_'+k:v for k,v in zip(('c','n','r','t','p'),p.extra)},
        at_components=p.parent,at_net_components=p.comp,at_net_broken=finite,at_net_ends=p.ids[p.f[finite].long()],
        at_parent_ends=p.ids[p.e[cut].long()],at_net_t=p.net_time[finite],
        at_sequence=np.array([0,p.parent_next,0,p.net_next],'i8'))

def restore(a,v,bounds=None):
    old=np.asarray(v['at_bounds'])
    p=build(a,old.tolist() if bounds is None else bounds)
    def get(name):
        arr=v['at_'+name]
        return arr if isinstance(arr,torch.Tensor) else tensor(arr)
    def remap(local):
        dims=old[1]-old[0]
        x=local//int(dims[1]*dims[2])+int(old[0,0]);y=local//int(dims[2])%int(dims[1])+int(old[0,1])
        z=local%int(dims[2])+int(old[0,2])
        return indices(p,(x*p.fullshape[1]+y)*p.fullshape[2]+z)
    saved=remap(torch.arange(int(np.prod(old[1]-old[0])),device=p.X.device))
    oldlabels=get('components');oldnet=get('net_components')
    if len(saved)!=p.n:
        dims=tuple(map(int,old[1]-old[0]));c=torch.zeros(dims,device=p.X.device,dtype=torch.bool)
        for axis in range(3):
            for side,end in ((0,old[0,axis]>0),(-1,old[1,axis]<a.fullshape[axis])):
                if end:c.select(axis,side).fill_(True)
        collar=c.flatten()
        for target,labels in ((p.parent,oldlabels),(p.comp,oldnet)):
            exterior=torch.unique(labels[collar])
            if len(exterior)!=1:raise ValueError('Cannot extend disconnected intact reference collar')
            target[:]=exterior[0]
    p.parent[saved]=oldlabels;p.comp[saved]=oldnet
    seq=v['at_sequence'];p.parent_next=int(seq[1]);p.net_next=int(seq[3])
    done=remap(get('done'));p.first[done]=get('first');p.locked[done]=get('locked');p.begF[done]=get('begF')
    p.consumed[remap(get('consumed'))]=True
    for owner,key in ((p.short,'parent_ends'),(p.finite,'net_ends')):
        global_ends=get(key)
        valid=slice(None) if p.retired is None else ~a.retired[global_ends.long()].any(1)
        ends=indices(p,global_ends[valid])
        match=p.edgeid(*ends.T) if owner is p.short else p.lookup(p.fkeys,p.forder,pairs_key(*ends.T,p.n))
        if torch.any(match<0):raise ValueError('Historical material connection absent on CUDA reference lattice: '+key)
        owner.cut[match]=1
        if owner is p.short:
            for target,name in ((p.face,'face'),(p.norm,'norm'),(p.face_no,'number'),(p.branch,'branch'),(p.cut_time,'time')):
                target[match]=get(name)[valid]
        else:p.net_time[match]=get('net_t')[valid]
    p.centers=get('centers');p.ns=get('normals');p.radii=get('radii');p.facet_time=get('times');p.sheets=get('sheets')
    src=get('sources').long();p.source=torch.where(src>=0,remap(src),src).int()
    p.extra=[get('extra_'+k) for k in ('c','n','r','t','p')];p.extra[-1]=remap(p.extra[-1])
    if 'at_open_bonds' in v:
        opened=get('open_bonds')
        if p.retired is not None:opened=opened[~a.retired[opened.long()].any(1)]
        ends=indices(p,opened)
        p.open_bonds=p.edgeid(*ends.T)
        if torch.any(p.open_bonds<0) or torch.any(p.short.cut[p.open_bonds]==0):
            raise ValueError('Certified open bond missing from restored irreversible graph')
    p.visibility=get('visibility')
    row=v['at_row'];keys=remap(get('keys'));vals=get('values')
    for i,j in zip(row,row[1:]):
        key,value=keys[int(i):int(j)],vals[int(i):int(j)];seq=key.argsort()
        p.atlas.append((key[seq],value[seq]))
    if bounds is None and getattr(a,'reconcile_retired',False):
        p.label(p.short,False,None)
        p.label(p.finite,True,None)
    p.refresh_masks()
    return p

