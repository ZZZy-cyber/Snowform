"""Conservative continuous, terrain-conforming FV subcell layers at the original specimen vertices."""
from common import *
from array_backend import arrays, blur as gaussian_filter
from schedule import inventory,film_times,smooth,mass
from drop_capillarity import cap_profile, place_cap
import csv,struct

def triangles(n,module=np):
    a=module.arange(n*n,dtype='i4').reshape(n,n)
    return module.stack([a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,:-1],a[1:,1:],a[:-1,1:]],-1).reshape(-1,3)

def signed_volume(v,faces):
    np=arrays(v)
    v=np.asarray(v,dtype=float)
    ref=v[0];a,b,c=(v[faces[:,i]]-ref for i in range(3))
    return np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6

def closed(t,used):
    m=len(used);idx=np.full(int(used.max())+1,-1);idx[used]=np.arange(m);t=idx[t]
    edges=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]);_,inv,num=np.unique(np.sort(edges,1),axis=0,return_inverse=True,return_counts=True)
    a,b=edges[num[inv]==1].T
    return np.vstack([t,t[:,::-1]+m,np.stack([b,a,a+m],1),np.stack([b,a+m,b+m],1)]).astype('i4')

class Surface:
    def __init__(self,g,control_axis=AX,*,kernel='linear'):
        np=arrays(g['axis'])
        use=abs(g['axis'])<=.0175+1e-12;self.axis=g['axis'][use];self.n=len(self.axis);self.ds=float(np.diff(self.axis)[0])
        sel=np.flatnonzero(use)
        self.base=g['height'][sel[:,None],sel[None,:]].astype(float).ravel()
        x,y=np.meshgrid(self.axis,self.axis,indexing='ij');self.xy=np.stack([x.ravel(),y.ravel()],1)
        self.tri=triangles(self.n,np)
        self.planar=self.lump(np.full(len(self.tri),.5*self.ds**2))
        self.actual=self.areas(self.base)
        # FV-centred bilinear shape functions clipped to the physical catchment boundary.
        # The grouped quadrature includes boundary vertices and their half-area weights.
        nc=len(control_axis);pitch=control_axis[1]-control_axis[0];u=(self.axis-control_axis[0])/pitch;indices=[];weights=[]
        self.kernel=kernel
        if kernel not in ('linear','cubic','radial'):raise ValueError(kernel)
        for k in range(nc):
            distance=abs(u-k)
            if kernel=='linear':
                w=np.maximum(0,1-distance)
            else:
                # Cardinal cubic B-spline, compact support of two FV pitches.
                # Its continuous slopes avoid a specular crease at every FV centre.
                w=np.where(distance<1,2/3-distance**2+.5*distance**3,
                           np.maximum(2-distance,0)**3/6)
            i=np.flatnonzero(w>1e-13)
            indices.append(i);weights.append(w[i])
        length=max(map(len,indices));vi=np.zeros((nc,length),int);vw=np.zeros((nc,length))
        for k,(i,w) in enumerate(zip(indices,weights)):
            vi[k,:len(i)]=i;vw[k,:len(i)]=w
        self.ids=(vi[:,None,:,None]*self.n+vi[None,:,None,:]).reshape(nc*nc,-1)
        self.w=(vw[:,None,:,None]*vw[None,:,None,:]).reshape(self.ids.shape)
        if kernel=='radial':
            # A circular Wendland C2 basis gives an isolated source a rounded
            # footprint. Tensor-product bases have square support at the wet front.
            delta=u[vi]-np.arange(nc)[:,None]
            radius=np.hypot(delta[:,None,:,None],delta[None,:,None,:]).reshape(self.ids.shape)/2
            self.w=np.where(self.w>0,np.maximum(1-radius,0)**4*(1+4*radius),0)
        self.w/=np.maximum(np.bincount(self.ids.ravel(),self.w.ravel(),minlength=len(self.base))[self.ids],1e-30)
        self.ice_basis=self.prepare(self.base,self.actual)
    def lump(self,values):
        np=arrays(values)
        return sum(np.bincount(self.tri[:,i],values,minlength=self.n**2) for i in range(3))/3
    def areas(self,z):
        np=arrays(z)
        d=z[self.tri];s=self.ds
        gx=(d[:,1]-d[:,0])/s;gy=(d[:,2]-d[:,1])/s
        gx[1::2]=(d[1::2,1]-d[1::2,2])/s;gy[1::2]=(d[1::2,2]-d[1::2,0])/s
        return self.lump(.5*s*s*np.sqrt(1+gx*gx+gy*gy))
    def prepare(self,base,actual):
        np=arrays(base)
        # Fill unresolved valleys first. Retain the terrain slope at scales larger than 0.45 mm.
        micro=base-gaussian_filter(base.reshape(self.n,self.n),.00045/self.ds,mode='nearest').ravel()
        # Vertex slope factor A_surface/A_projected changes vertical head into normal depth.
        weight=self.w*actual[self.ids]*(self.planar/actual)[self.ids]
        h=micro[self.ids];order=np.argsort(h,axis=1);v=np.take_along_axis(h,order,1);p=np.take_along_axis(weight,order,1)
        area=np.cumsum(p,axis=1);moment=np.cumsum(p*v,axis=1)
        return h,area,moment,np.maximum(0,v*area-moment)
    def layer(self,volume,basis):
        h,area,moment,threshold=basis;vol=volume.ravel()
        idx=(threshold<=vol[:,None]).sum(1)-1;row=np.arange(len(vol))
        head=(vol+moment[row,idx])/np.maximum(area[row,idx],1e-30)
        d=self.w*np.maximum(head[:,None]-h,0);d[vol<=0]=0
        local=(d*self.planar[self.ids]).sum(1)
        z=np.bincount(self.ids.ravel(),d.ravel(),minlength=self.n**2)
        return z,float(np.max(abs(local-vol)))
    def height(self,z,x,y):
        u=np.clip((x-self.axis[0])/self.ds,0,self.n-1.0000001);v=np.clip((y-self.axis[0])/self.ds,0,self.n-1.0000001)
        i=u.astype(int)*self.n+v.astype(int);u=u%1;v=v%1
        return (1-np.maximum(u,v))*z[i]+np.maximum(u-v,0)*z[i+self.n]+np.minimum(u,v)*z[i+self.n+1]+np.maximum(v-u,0)*z[i+1]
    def points(self,z,d,used):
        return np.vstack([np.c_[self.xy[used],(z+d)[used]],np.c_[self.xy[used],z[used]]]).astype('f4')

class MDD:
    def __init__(self,path,n,frames):
        self.stream=path.open('wb');self.stream.write(struct.pack('>ii',frames,n));self.stream.write((np.arange(frames)/30).astype('>f4').tobytes())
    def add(self,points):self.stream.write(np.asarray(points,'>f4').tobytes())

def drop_model(np=np):
    t=np.linspace(0,np.pi/2,33)[1:];angle=np.arange(96)*2*np.pi/96
    r=np.sin(t)[:,None];xy=np.vstack([[0.,0.],np.stack([r*np.cos(angle),r*np.sin(angle)],-1).reshape(-1,2)])
    z=np.r_[1.,np.repeat(np.cos(t),len(angle))];z[abs(z)<1e-12]=0.
    rings=np.arange(1,len(xy)).reshape(len(t),len(angle));nexts=np.roll(rings,-1,1)
    top=np.concatenate([np.stack([np.zeros(len(angle),int),rings[0],nexts[0]],1),np.stack([rings[:-1],rings[1:],nexts[1:],rings[:-1],nexts[1:],nexts[:-1]],-1).reshape(-1,3)])
    faces=np.r_[top,top[:,::-1]+len(xy)]
    v=np.r_[np.c_[xy,z],np.c_[xy,-z]]
    corr=(4*np.pi/3/signed_volume(v,faces))**(1/3)
    return xy*corr,z*corr,faces

def drop_frame(t,d,chart,support,template):
    xy,z,tr=template;_,remaining,_=inventory(t,d,CFG);r=d['diameter_mm']*.0005
    hit=d['impact_s'];dt=t-hit;fall=(2*CFG['freefall_height_m']/9.81)**.5
    scale=r*max(remaining/mass(d,CFG),0)**(1/3)
    center=np.array(d['xy_mm'])*.001
    if dt>=0 and remaining>1e-15:
        volume=remaining/CFG['water_density']
        profile=cap_profile(np,template,center,r,volume,dt,CFG)
        surface=chart.height(support,*profile[0].T)
        points=place_cap(np,profile,surface,tr,volume)
        points,clearance=touch_surface(points,chart,support,tr)
        return points,remaining,clearance
    p=center+xy*scale;half=z*scale
    surface=chart.height(support,*p.T);tan=max(surface+half)
    if dt < -fall:
        full=center+xy*r;tan=max(chart.height(support,*full.T)+z*r)
        bottom=tan+CFG['freefall_height_m']+r*z.max()-scale*z.max()-half
    elif dt < 0:
        bottom=tan+CFG['freefall_height_m']-.5*9.81*(dt+fall)**2-half
    else:bottom=surface
    points=np.r_[np.c_[p,bottom+2*half],np.c_[p,bottom]].astype('f4')
    clearance=float(min(bottom-surface))
    return points,remaining,clearance

def touch_surface(points,chart,support,tr):
    # Use the same float32 coordinates as the evaluated Cycles mesh. Intersect all
    # pairs exactly in XY and retain one single-precision rounding unit at contact.
    from contact_audit import kernel
    if not hasattr(touch_surface,'fun'):touch_surface.fun=kernel()
    bed=np.ascontiguousarray(support.astype('f4'),dtype='f8')
    faces=np.ascontiguousarray(tr[:len(tr)//2],dtype='i4')
    def gap():
        low=np.ascontiguousarray(points[len(points)//2:],dtype='f8')
        return touch_surface.fun(bed,chart.n,chart.axis[0],chart.ds,low,faces,len(faces))
    clearance=gap()
    ulp=float(np.spacing(points[:,2].max()));delta=np.ceil((.25e-9-clearance)/ulp)*ulp
    points[:,2]=(points[:,2].astype(float)+delta).astype('f4')
    return points,gap()

def main():
    chart=Surface(dict(np.load(OUT/'geometry/terrain.npz')));times=np.loadtxt(OUT/'cache/snapshot_times.csv',delimiter=',',skiprows=1)[:,1]
    a=[];b=[]
    for j in range(len(times)):
        with np.load(OUT/f'cache/state_{j:04d}.npz') as q:a.append(q['film_ice_kg']);b.append(q['film_liquid_kg'])
    a=np.asarray(a);b=np.asarray(b);geom=OUT/'geometry'
    keep=((a+b).max(0)>0).ravel()
    enabled=np.bincount(chart.ids.ravel(),(chart.w*keep[:,None]).ravel(),minlength=len(chart.base))>0
    tri=chart.tri[enabled[chart.tri].any(1)];used=np.unique(tri);faces=closed(tri,used);base=chart.points(chart.base,chart.base*0,used);template=drop_model()
    np.savez_compressed(geom/'shell_topology.npz',base=base,faces=faces,drop_faces=template[2],used=used,axis=chart.axis)
    clock=film_times(CFG,times[-1]);screen=clock.copy();screen[480:510]=0
    timeline=np.r_[screen,[0,CFG['drops'][0]['impact_s']+.008,43.35,170,times[-1]]]
    iw=MDD(geom/'ice.mdd',len(base),len(timeline));ww=MDD(geom/'water.mdd',len(base),len(timeline));dw=MDD(geom/'drop.mdd',2*len(template[0]),len(timeline))
    fcsv=(OUT/'metrics/geometry_frames.csv').open('w');writer=None;old=None
    for f,t in enumerate(timeline,1):
        idx=np.interp(t,times,np.arange(len(times)));lo=int(idx);hi=min(lo+1,len(times)-1);u=idx-lo
        if old!=idx:
            i=(1-u)*a[lo]+u*a[hi];l=(1-u)*b[lo]+u*b[hi]
            di,ei=chart.layer(i/917,chart.ice_basis);interface=chart.base+di
            As=chart.areas(interface);dl,el=chart.layer(l/1000,chart.prepare(interface,As));support=interface+dl
            iv=chart.points(chart.base,di,used);wv=chart.points(interface,dl,used)
            # float32 file and independent closed, oriented tetrahedra, including perimeter walls.
            vi=signed_volume(iv,faces);vw=signed_volume(wv,faces)
            ii=float(i.sum());ll=float(l.sum());old=idx
        d=next((d for d in CFG['drops'] if t<=d['impact_s']+CFG['transfer_s']+1e-10),CFG['drops'][-1])
        dv,remaining,clear=drop_frame(t,d,chart,support.astype('f4').astype(float),template);vd=signed_volume(dv,template[2])
        iw.add(iv);ww.add(wv);dw.add(dv)
        row=dict(frame=f,physical_s=t,cache_index=idx,drop_index=CFG['drops'].index(d)+1,drop_kg=remaining,drop_mesh_m3=vd,clearance_m=clear,
                 surface_ice_kg=ii,surface_liquid_kg=ll,ice_mesh_m3=vi,water_mesh_m3=vw,ice_error_m3=vi-ii/917,water_error_m3=vw-ll/1000,
                 max_cell_error_m3=max(ei,el),max_ice_dz_m=di.max(),max_ice_normal_m=(di*chart.planar/chart.actual).max(),max_surface_dz_m=(di+dl).max())
        if writer is None:writer=csv.DictWriter(fcsv,row);writer.writeheader()
        writer.writerow(row)
        if f in (1,266,361,420,480,605):
            np.savez_compressed(geom/f'section_{f:03d}.npz',axis=chart.axis,bed=chart.base.reshape(chart.n,chart.n),ice=di.reshape(chart.n,chart.n),water=dl.reshape(chart.n,chart.n))
        if f%100==0:print('geometry',f,flush=True)
    for stream in (iw,ww,dw):stream.stream.close()
    fcsv.close()
    # Portable mesh with only physically occupied triangles; remove coincident dry faces.
    iv=chart.points(chart.base,di,used);th=(iv[:len(used),2]-iv[len(used):,2])
    active=faces[(th[faces%len(used)]>0).any(1)]
    with (geom/'final_surface_ice.ply').open('wb') as out:
        out.write(f'ply\nformat binary_little_endian 1.0\ncomment coordinates in metres\nelement vertex {len(iv)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(active)}\nproperty list uchar int vertex_indices\nend_header\n'.encode())
        out.write(iv.astype('<f4').tobytes());packed=np.empty(len(active),dtype=[('size','u1'),('ids','<i4',(3,))]);packed['size']=3;packed['ids']=active;out.write(packed.tobytes())
if __name__=='__main__':main()
