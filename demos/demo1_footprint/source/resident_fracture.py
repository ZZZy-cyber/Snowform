"""Reference-material fracture state in CUDA memory. Host code schedules kernels and checkpoint I/O."""
import torch
from device import tensor
from atlas_device import DeviceGraph


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1.e-30)

def dot(a,b):
    return (a*b).sum(-1)

def mv(f,v):
    return (f@v.unsqueeze(-1)).squeeze(-1)

def present(keys, query):
    if not len(keys):return torch.zeros_like(query,dtype=torch.bool)
    i=torch.searchsorted(keys,query.contiguous()).clamp_max(len(keys)-1)
    return keys[i]==query

def pairs_key(a,b,n):
    return torch.minimum(a,b).long()*n+torch.maximum(a,b)

def sat(edges,x,F,half):
    """Fifteen face/edge separating axes, in native tie order."""
    a,b=edges.long().T
    A=(F[a]*half[a,None,:]).transpose(1,2)
    B=(F[b]*half[b,None,:]).transpose(1,2)
    d=x[b]-x[a]
    best=torch.full_like(d[:,0],-1.e99);normal=torch.zeros_like(d)
    for j in range(3):
        axes=[torch.linalg.cross(A[:,j],A[:,(j+1)%3]),torch.linalg.cross(B[:,j],B[:,(j+1)%3])]
        axes.extend(torch.linalg.cross(A[:,j],B[:,k]) for k in range(3))
        for axis in axes:
            length=axis.norm(dim=1)
            s=dot(d,axis);gap=s.abs()
            for k in range(3):gap=gap-(dot(A[:,k],axis).abs()+dot(B[:,k],axis).abs())
            gap=gap/length.clamp_min(1.e-30)
            better=(length>=1.e-24)&(gap>best)
            n=axis*torch.where(s<0,-1.,1.)[:,None]/length.clamp_min(1.e-30)[:,None]
            normal=torch.where(better[:,None],n,normal);best=torch.where(better,gap,best)
    return best,normal


class ResidentPatch:
    def __init__(self,k,p):
        import numpy as np
        self.k=k;self.hp=p.hp;self.radius=p.band.radius;self.w=.00012
        self.X=tensor(p.X);self.half=tensor(p.band.half);self.ids=tensor(p.ids);self.n=len(p.ids)
        self.N=int(p.shape.prod());self.shape=tuple(map(int,p.end-p.start));self.start=tuple(map(int,p.start))
        self.mass=tensor(p.band.mass);self.collar=tensor(p.collar)
        self.xy=self.X.reshape(*self.shape,3)[:,:,0,:2]
        self.pitch=tensor(p.lay['pitch_xy'])
        self.pitch_value=tuple(map(float,p.lay['pitch_xy']))
        self.dz=2*self.half[:,2].reshape(self.shape)[:,:,0]
        self.dz_min=float(p.lay['dz'].min())
        self.short=DeviceGraph(k,p.band);self.finite=DeviceGraph(k,p.net)
        self.e=self.short.edges;self.f=self.finite.edges
        self.edge_keys,self.order=torch.sort(pairs_key(*self.e.T,self.n))
        self.fkeys,self.forder=torch.sort(pairs_key(*self.f.T,self.n))
        b=p.band
        for key,host in dict(first=b.first,locked=b.locked,begF=b.begF,consumed=b._consumed,
                             behind=b.behind,ahead=b.ahead,back=b.back_edge,front=b.front_edge,
                             face=b.edge_face_X,norm=b.edge_normal_X,branch=b.branch_number,
                             face_no=b.face_number,cut_time=b.edge_time_s,net_time=p.net.failure_s,
                             parent=b.component,comp=p.net.component,centers=b.centers_X,ns=b.normals_X,
                             radii=b.radii_m,source=b.patch_source,sheets=np.asarray(b._sheet,'i4'),
                             facet_time=b.times,local_edge=p.net.local_edge).items():setattr(self,key,tensor(host))
        self.parent_next=int(b.next_id);self.net_next=int(p.net.next_component)
        self.atlas=[]
        for chart in b._atlas:
            keys=tensor(np.array(list(chart),'i8'))
            vals=tensor(np.array(list(chart.values()),'d'))
            seq=keys.argsort();self.atlas.append((keys[seq],vals[seq]))
        records=list(zip(*b.extra)) if b.extra else ([],[],[],[],[])
        self.extra=[tensor(np.asarray(a,dt).reshape(shape)) for a,dt,shape in
                    zip(records,['d','d','d','d','i8'],[(-1,3),(-1,3),(-1,),(-1,),(-1,)])]
        self.maxhalf=b.maxhalf
        self.visibility=tensor(getattr(p,'blocked_pairs',np.empty(0,'i8')))
        self.offsets={}
        self.last_new=None
        self.bulk_cache=None
        self.direct=None
        self.refresh_masks()
    def lookup(self,keys,order,q):
        if not len(keys):return torch.full_like(q,-1)
        ix=torch.searchsorted(keys,q.contiguous()).clamp_max(len(keys)-1)
        return torch.where(keys[ix]==q,order[ix],-1)
    def edgeid(self,a,b):
        return self.lookup(self.edge_keys,self.order,pairs_key(a,b,self.n))
    def ball(self,q,r):
        # Enumerate an enclosing box in material coordinates, using each tested
        # column's vertical pitch. No host spatial tree or per-query CPU scan.
        import math
        if not len(q):
            z=self.ids[:0];return z,z
        pitch_xy=self.pitch_value
        bx,by,bz=[math.ceil(r/v)+1 for v in (*pitch_xy,self.dz_min)]
        extent=(bx,by,bz);dev=q.device
        if extent not in self.offsets:
            self.offsets[extent]=torch.cartesian_prod(*[torch.arange(-v,v+1,device=dev) for v in extent])
        off=self.offsets[extent]
        xy=torch.round((q[:,:2]-self.xy[0,0])/self.pitch).long()
        gx=xy[:,0,None]+off[:,0];gy=xy[:,1,None]+off[:,1]
        nx,ny,nz=self.shape
        good=(gx>=0)&(gx<nx)&(gy>=0)&(gy<ny)
        dz=self.dz[gx.clamp(0,nx-1),gy.clamp(0,ny-1)]
        gz=torch.round(q[:,2,None]/dz-.5).long()-self.start[2]+off[:,2]
        good&=(gz>=0)&(gz<nz)
        row,col=good.nonzero(as_tuple=True)
        ids=(gx[row,col]*ny+gy[row,col])*nz+gz[row,col]
        hit=(self.X[ids]-q[row]).square().sum(1)<=r*r
        if getattr(self,'retired',None) is not None:hit&=~self.retired[ids]
        return row[hit],ids[hit]
    def chart_values(self,s,ids,c,n,r):
        d=dot(self.X[ids]-c,n)
        tol=32*torch.finfo(d.dtype).eps*torch.maximum(c.abs().max(),r.clamp_min(1.e-12))
        d=torch.where(d.abs()<=tol,0.,d)
        if s is not None:
            keys,vals=self.atlas[s]
            if len(keys):
                ix=torch.searchsorted(keys,ids.contiguous()).clamp_max(len(keys)-1)
                d=torch.where(keys[ix]==ids,vals[ix],d)
        return d,tol
    def remember(self,s,ids,values):
        keys,vals=self.atlas[s]
        new=~present(keys,ids);keys=torch.cat((keys,ids[new]))
        vals=torch.cat((vals,values[new]));seq=keys.argsort()
        self.atlas[s]=keys[seq],vals[seq]
    def disk(self,a,b,c,n,r,s=None,record=False):
        ids,inv=torch.unique(torch.cat((a,b)),return_inverse=True)
        d,tol=self.chart_values(s,ids,c,n,r)
        da,db=d[inv].chunk(2)
        cross=(da<0)!=(db<0);j=torch.where(cross)[0]
        p=self.X[a[j]]+(da[j]/(da[j]-db[j]))[:,None]*(self.X[b[j]]-self.X[a[j]])
        dv=p-c
        if s is not None:dv=dv-dot(dv,n)[:,None]*n
        hit=dv.square().sum(1)<=(r+tol)**2
        if record:
            dv=self.X[ids]-c;dv=dv-dot(dv,n)[:,None]*n
            keep=dv.square().sum(1)<=(r+self.maxhalf)**2
            self.remember(s,ids[keep],d[keep])
        return j[hit],p[hit]
    def insert(self,c,n,source,t):
        n=unit(n);n=torch.where(n[n.abs().argmax()]>=0,n,-n)
        r=c.new_tensor(1.10*self.hp);dx=c-self.centers
        linked=torch.where((dot(self.ns,n).abs()>.65)&(dot(dx,self.ns).abs()<1.15*self.hp)&
                           (dx.norm(dim=1)<2.9*self.hp))[0]
        if len(linked):
            parent=linked[dx[linked].norm(dim=1).argmin()];s=int(self.sheets[parent])
            n=torch.where(dot(n,self.ns[parent])>=0,n,-n)
            for idx in linked.unbind():
                other=int(self.sheets[idx])
                if other==s:continue
                sign=torch.where(dot(self.ns[idx],n)>=0,1.,-1.)
                keys,vals=self.atlas[other];self.remember(s,keys,sign*vals)
                mask=self.sheets==other;self.ns[mask]*=sign;self.sheets[mask]=s
        else:
            s=len(self.atlas);self.atlas.append((self.ids[:0],c[:0]))
        # Include all candidate midpoints, including both endpoints up to maxhalf away.
        _,region=self.ball(c[None],float(1.1*self.hp+2*self.maxhalf)+1.e-14)
        a,b=torch.triu_indices(len(region),len(region),1,device=c.device)
        aa,bb=region[a],region[b];ix=self.edgeid(aa,bb);good=ix>=0;ix=ix[good]
        ab=self.e[ix].long();mid=(self.X[ab[:,0]]+self.X[ab[:,1]])*.5
        ix=ix[(self.short.cut[ix]==0)&((mid-c).norm(dim=1)<=r+self.maxhalf)]
        if len(ix):
            a,b=self.e[ix].long().T;j,point=self.disk(a,b,c,n,r,s,True);cut=ix[j]
            self.short.cut[cut]=1;self.face[cut]=point;self.cut_time[cut]=t
            self.norm[cut]=torch.where((dot(self.X[b[j]]-self.X[a[j]],n)>=0)[:,None],n,-n)
            self.face_no[cut]=len(self.centers)
        self.centers=torch.cat((self.centers,c[None]));self.ns=torch.cat((self.ns,n[None]))
        self.radii=torch.cat((self.radii,r[None]));self.sheets=torch.cat((self.sheets,self.sheets.new_tensor([s])))
        self.source=torch.cat((self.source,source.reshape(1).to(self.source)))
        self.facet_time=torch.cat((self.facet_time,c.new_tensor([t])))
    def crests(self,F,kappa,ready):
        cand=torch.where(ready&~self.consumed)[0];priority=kappa[cand].argsort(descending=True,stable=True)
        for i in cand[priority].unbind():
            n=self.locked[i];c=self.X[i]
            if not (mv(F[i],n).norm()>1+64*torch.finfo(c.dtype).eps):continue
            _,nb=self.ball(c[None],self.radius)
            d=self.X[nb]-c;l=d.norm(dim=1);keep=l>1.e-10*self.hp
            d,l,nb=d[keep],l[keep],nb[keep]
            if len(d)<3:continue
            u=unit(d);q=kappa[nb]-kappa[i];along=dot(u,n).abs()>.82
            if torch.any(along&(q>torch.maximum(kappa[i].abs()*1.e-8,c.new_tensor(1.e-12)))):continue
            if q.abs().max()<=torch.maximum(kappa[i].abs()*1.e-10,c.new_tensor(1.e-13)):continue
            g=u*(q/l.clamp_min(1.e-14))[:,None]
            val,vec=torch.linalg.eigh((g*(1-(l/self.radius)**2).square()[:,None]).T@g)
            v=vec[:,-1];n=unit(n+(val[-1]-val[-2])/val[-1].clamp_min(1.e-30)*dot(v,n)*v)
            dv=c-self.centers;z=dot(dv,self.ns);tan=(dv-z[:,None]*self.ns).norm(dim=1)
            valid=(dot(self.ns,n).abs()>=.70)&(z.abs()<=.5*self.radius)
            self.consumed[i]=True
            if torch.any(valid&(tan<.66*self.hp)):continue
            guide=torch.where(valid&(tan<=1.7*self.hp)&(z.abs()<=.72*self.hp))[0]
            if len(guide):
                best=guide[tan[guide].argmin()];c=c-z[best].clamp(-.5*self.hp,.5*self.hp)*self.ns[best]
            self.insert(c,n,i,t=self.now)
    def release(self,done,x,F):
        # Evaluate only live material edges with fully failed endpoints.
        a,b=self.e.T
        ids=torch.where((self.short.cut==0)&done[a.long()]&done[b.long()])[0]
        if not len(ids):return
        a,b=self.e[ids].long().T;dv=self.X[b]-self.X[a]
        na,nb=self.locked[a],self.locked[b]
        n=unit(na+torch.where(dot(na,nb)>=0,1.,-1.)[:,None]*nb)
        n=torch.where((dot(dv,n)>=0)[:,None],n,-n)
        def pull(f,normal):return torch.linalg.solve(f.transpose(1,2),normal.unsqueeze(2)).squeeze(2)
        spatial=unit(pull(F[a],n)+pull(F[b],n))
        delta=x[b]-x[a];L=self.behind[ids];R=self.ahead[ids]
        back=self.back[ids];front=self.front[ids]
        gl=(L>=0)&(back>=0)&~self.short.cut[back.clamp_min(0)].bool()
        gr=(R>=0)&(front>=0)&~self.short.cut[front.clamp_min(0)].bool()
        left=dot(x[a]-x[L],spatial);right=dot(x[R]-x[b],spatial)
        pred=torch.where(gl&gr,(left+right)*.5,torch.where(gl,left,right))
        proj=dot(delta,spatial)
        widths=dot(mv(F[a].transpose(1,2),spatial).abs(),self.half[a])+dot(mv(F[b].transpose(1,2),spatial).abs(),self.half[b])
        limit=dot(dv,n)*.5*(pull(self.begF[a],n).norm(dim=1).reciprocal()+pull(self.begF[b],n).norm(dim=1).reciprocal())
        mode=(dot(n,unit(dv)).abs()>1.e-6)&(proj>limit+self.w)&(((gl|gr)&(proj-pred>self.w))|(proj-widths>self.w))
        gap,sat_n=sat(self.e[ids],x,F,self.half)
        ref=unit(mv((F[a]+F[b]).transpose(1,2),sat_n));orientation=dot(dv,ref)
        void=(gap>self.w)&(orientation.abs()>self.hp*1.e-8)
        n=torch.where(void[:,None],torch.where((orientation>=0)[:,None],ref,-ref),n)
        take=mode|void;mid=(self.X[a]+self.X[b])*.5
        from resident_domains import crossings
        cross,q,ref=crossings(self,done,x,F,a,b)
        take|=cross;n=torch.where(cross[:,None],ref,n);mid=torch.where(cross[:,None],q,mid)
        cut=ids[take];cnt=len(cut)
        if not cnt:return
        prev=len(self.extra[0]);self.branch[cut]=torch.arange(prev,prev+cnt,device=x.device,dtype=self.branch.dtype)
        self.short.cut[cut]=1;self.norm[cut]=n[take];self.face[cut]=mid[take];self.cut_time[cut]=self.now
        more=[mid[take],n[take],x.new_full((cnt,),.55*self.hp),x.new_full((cnt,),self.now),a[take]]
        self.extra=[torch.cat((old,new)) for old,new in zip(self.extra,more)]
    def label(self,graph,net,removed):
        if removed is not None and not len(removed):return
        labels=self.comp if net else self.parent
        roots=graph.roots()
        if removed is not None:
            ends=graph.edges[removed].long()
            if torch.all(roots[ends[:,0]]==roots[ends[:,1]]):return
        # Group by (prior component, canonical root). Mass is reduced only
        # when some old component has actually split.
        codes=labels.long()*self.n+roots.long()
        retired=getattr(self,'retired',None)
        if retired is None:
            pieces,inv=torch.unique(codes,return_inverse=True)
        else:
            pieces,live_inverse=torch.unique(codes[~retired],return_inverse=True)
            inv=torch.full_like(codes,-1);inv[~retired]=live_inverse
        parents=pieces//self.n
        par,cnt=torch.unique_consecutive(parents,return_counts=True)
        for tag in par[cnt>1].unbind():
            groups=torch.where(parents==tag)[0]
            # Explicit sums preserve the mass-tie ordering by smallest original point ID.
            weight=torch.stack([self.mass[inv==j].sum() for j in groups])
            keep=groups[weight.argmax()]
            for j in groups[groups!=keep].unbind():
                if net:labels[inv==j]=self.net_next;self.net_next+=1
                else:labels[inv==j]=self.parent_next;self.parent_next+=1
    def face_pairs(self,c,n,r,s,extra):
        _,region=self.ball(c[None],float(r)+.005000000001)
        a,b=torch.triu_indices(len(region),len(region),1,device=c.device)
        a,b=region[a],region[b]
        use=(self.X[a]-self.X[b]).square().sum(1)<=.005**2
        if extra:use&=(self.first[a]>=0)|(self.first[b]>=0)
        a,b=a[use],b[use];j,_=self.disk(a,b,c,n,r,s)
        return pairs_key(a[j],b[j],self.n)
    def refresh_masks(self):
        a,b=self.f[self.finite.cut.bool()].long().T
        self.direct=pairs_key(self.ids[a],self.ids[b],self.N).sort().values
        if self.collar.any():bulk=self.comp[self.collar][0]
        else:bulk=self.comp.new_zeros(())
        global_comp=bulk.expand(self.N).clone();global_comp[self.ids]=self.comp
        self.masks=self.direct,self.visibility,global_comp
        self.cuts=len(self.direct)
    def update(self,x,F,kappa,damage,normal,eligible,t):
        self.now=t;done=damage>=1.-8*torch.finfo(damage.dtype).eps
        if torch.any(done&self.collar):raise ValueError('Resident fracture patch requires a larger reference region')
        fresh=done&(self.first<0);self.first[fresh]=t
        self.locked[fresh]=unit(mv(F[fresh].transpose(1,2),normal[fresh]));self.begF[fresh]=F[fresh]
        old=self.short.cut.clone();prior=self.parent.clone()
        begin=len(self.centers);ex=len(self.extra[0])
        self.crests(F,kappa,done&eligible)
        crest=self.short.cut.clone() if begin!=len(self.centers) else old
        if begin!=len(self.centers):self.label(self.short,False,torch.where(crest!=old)[0])
        self.release(done,x,F)
        from facet_ligament import release_crossed,certify_existing
        transferred=release_crossed(self,done,x,F)
        certify_existing(self,done,x,F)
        if ex!=len(self.extra[0]) or transferred:self.label(self.short,False,torch.where(self.short.cut!=crest)[0])
        if begin==len(self.centers) and ex==len(self.extra[0]) and not transferred:return False
        # One graph ledger for each reference graph. A visibility shadow may
        # only sever long finite chords; short ligaments follow their own history.
        new=[];chords=[]
        def register(c,n,r,s,extra):
            keys=self.face_pairs(c,n,r,s,extra);new.append(keys)
            # The native upper-triangle finite CSR queries owners within
            # radius+3 mm. A chart's saved sides can cast a 5 mm shadow even
            # when the owner of a finite chord lies outside that smaller ball.
            owner=keys//self.n
            inside=(self.X[owner]-c).norm(dim=1)<=r+.003+1.e-15
            chords.append(keys[inside])
        for j in range(begin,len(self.centers)):
            register(self.centers[j],self.ns[j],self.radii[j],int(self.sheets[j]),False)
        if ex<len(self.extra[0]):
            from batch_visibility import extra_pairs
            visible,cut_chords=extra_pairs(self,ex,len(self.extra[0]))
            new.append(visible);chords.append(cut_chords)
        affected=torch.where(prior!=self.parent)[0]
        for group in affected.split(256):
            if not len(group):continue
            row,b=self.ball(self.X[group],.005);a=group[row];take=self.parent[a]!=self.parent[b]
            new.append(pairs_key(a[take],b[take],self.n))
        keys=torch.unique(torch.cat(new)) if new else self.ids[:0]
        a,b=keys//self.n,keys%self.n
        self.visibility=torch.unique(torch.cat((self.visibility,pairs_key(self.ids[a],self.ids[b],self.N))))
        fi=self.lookup(self.fkeys,self.forder,torch.cat(chords)) if chords else self.ids[:0]
        fi=fi[fi>=0];fi=fi[self.local_edge[fi]<0]
        short=self.e[(self.short.cut!=old)].long();short_key=pairs_key(*short.T,self.n)
        short_ix=self.lookup(self.fkeys,self.forder,short_key)
        all_cut=torch.cat((fi,short_ix[short_ix>=0]))
        if len(affected):
            ai,bi=self.f.long().T
            all_cut=torch.cat((all_cut,torch.where(self.parent[ai]!=self.parent[bi])[0]))
        all_cut=all_cut[self.finite.cut[all_cut]==0];self.finite.cut[all_cut]=1;self.net_time[all_cut]=t
        if len(all_cut):self.label(self.finite,True,all_cut)
        self.refresh_masks();return True

