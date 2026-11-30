"""Local non-graph Young-energy trials, true ice/film Boolean and material provenance."""
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq,minimize
from scipy.spatial import cKDTree
from axisymmetric import GAMMA,THETA
from bridge import bridge_test

try:
    import manifold3d as mf
except ImportError:
    if os.environ.get('SNOWFORM_MANIFOLD_PATH'):
        sys.path.insert(0,os.environ['SNOWFORM_MANIFOLD_PATH'])
    import manifold3d as mf

STAGE=Path(__file__).resolve().parents[1]


def mesh_manifold(v,f):
    mid=mf.Manifold.reserve_ids(1)
    mesh=mf.Mesh64(np.ascontiguousarray(v*1e3),np.ascontiguousarray(f,dtype='u8'),
                   run_index=np.array([0,len(f)*3],'u8'),run_original_id=np.array([mid],'u4'),
                   face_id=np.arange(len(f),dtype='u8'))
    out=mf.Manifold(mesh)
    if out.status()!=mf.Error.NoError:raise ValueError(f'open Boolean input: {out.status()}')
    return out,mid


def unpack(body):
    result=body.to_mesh64()
    v=np.asarray(result.vert_properties)[:,:3].copy()*1e-3
    f=np.asarray(result.tri_verts,dtype='i4')
    start=np.asarray(result.run_index,dtype='i8')//3
    owner=np.repeat(np.asarray(result.run_original_id,dtype='i8'),np.diff(start))
    fid=np.asarray(result.face_id,dtype='i8')
    if len(owner)!=len(f):raise ValueError('missing Boolean provenance')
    return v,f,owner,fid


def areas(v,f):
    p=v[f]
    return .5*np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)


def debit(data,items):
    """Leave a funded 1.5 um roughness-scale precursor, debit the named local sources."""
    orig=copy.deepcopy(data)
    sites=[]
    booked=set()
    for item,path in items:
        with (nullcontext(path) if isinstance(path,dict) else np.load(path)) as source:
            mass=0.;shares=[]
            for prefix,sign in [('upper',1),('lower',-1)]:
                nodes=source[prefix+'_source_node']
                if not len(nodes):continue
                ids=np.flatnonzero(data['film_side']==sign)
                order=np.argsort(data['film_node'][ids])
                src=data['film_node'][ids][order]
                ix=np.searchsorted(src,nodes)
                on=ix<len(src)
                on[on]=src[ix[on]]==nodes[on]
                loc=ids[order[ix[on]]]
                clean=np.array([(int(n),sign) not in booked for n in nodes])
                if not clean.all():raise ValueError('overlapping water debit')
                booked.update((int(n),sign) for n in nodes)
                take=np.minimum(source[prefix+'_film_volume_m3'][on],
                                np.maximum(0.,data['film_volume_m3'][loc]-1.5e-6*data['film_area_m2'][loc]))
                data['film_volume_m3'][loc]-=take
                side=float(take.sum())
                for pid in np.unique(source[prefix+'_pool_id']):
                    if pid<0:continue
                    rr=np.flatnonzero((data['pool_id']==pid)&(data['pool_side']==sign))
                    if not len(rr):continue
                    target=rr[0]
                    start,end=data['pool_source_offsets'][target:target+2]
                    pnodes=data['pool_source_node'][start:end]
                    offered=source[prefix+'_pool_id']==pid
                    ss=nodes[offered];vv=source[prefix+'_pool_volume_m3'][offered]
                    ix=np.argsort(ss);ss=ss[ix];vv=vv[ix]
                    pos=np.searchsorted(ss,pnodes)
                    mask=pos<len(ss)
                    mask[mask]=ss[pos[mask]]==pnodes[mask]
                    payments=np.minimum(data['pool_source_volume_m3'][start:end][mask],vv[pos[mask]])
                    add=float(payments.sum())
                    if add>data['pool_volume_m3'][target]+1e-24:raise ValueError('double-debited pool')
                    data['pool_source_volume_m3'][np.arange(start,end)[mask]]-=payments
                    data['pool_volume_m3'][target]=max(0.,data['pool_volume_m3'][target]-add)
                    side+=add
                mass+=side;shares.append(side)
        if mass>1e-21:sites.append(dict(item,volume_m3=mass,debit_side_m3=shares))
    return orig,sites


def channel_key(body_id,ice_id,wid,nf_air,fid):
    if body_id==ice_id:return 'dry'
    if body_id==wid:return 'dry' if fid>=nf_air else 'wet'
    return 'free'


def try_wrap(site,obs,ice,ice_id,water,wid,nf_air,smooth_n=48,hint=None):
    V=site['volume_m3'];mmV=V*1e9
    a,b=np.asarray(site['rim_a_xyz_m']),np.asarray(site['rim_b_xyz_m'])
    center=.5*(a+b)
    rf=(3*V/(4*np.pi))**(1/3)
    axis=site['axis_deg']
    # Candidate center stays in the tested patch of wet ice. The contact line
    # is the actual intersection, not a ring drawn on a plane.
    anchors=([('wet_rim',a)] if site.get('kind')==1 else [('rim_a',a),('rim_b',b),('midpoint',center)])
    # Crop only the blockers; every trial lies strictly inside the box.
    radius_box=max(4.7*rf*1e3,np.linalg.norm(b-a)*0.6e3+4*rf*1e3)
    cube=mf.Manifold.cube((2*radius_box,)*3,center=True).translate(tuple(center*1e3))
    icy=ice^cube
    existing=[obs[0]^cube]
    for q in obs[1:]:
        bb=np.array(q.bounding_box()).reshape(2,3)
        if np.all(bb[1]>=center*1e3-radius_box)&np.all(bb[0]<=center*1e3+radius_box):
            existing.append(q^cube)
    # The closed union is local. Candidate scale estimates use surface
    # quadrature of its exact occupied columns; the final area comparison
    # and volume root always use the actual Boolean, in millimetres.
    blockers=mf.Manifold.batch_boolean([icy,*existing],mf.OpType.Add)
    bv,bf,bo,bi=unpack(blockers)
    bp=bv[bf]*1e3
    weights=np.cross(bp[:,1]-bp[:,0],bp[:,2]-bp[:,0])[:,2]/6
    quad=np.vstack([(4*bp[:,0]+bp[:,1]+bp[:,2])/6,
                    (bp[:,0]+4*bp[:,1]+bp[:,2])/6,
                    (bp[:,0]+bp[:,1]+4*bp[:,2])/6])
    wq=np.tile(weights,3)
    bn=np.cross(bp[:,1]-bp[:,0],bp[:,2]-bp[:,0])
    ba=np.linalg.norm(bn,axis=1)
    bn/=np.maximum(ba[:,None],1e-25)
    q_area=np.tile(ba/6,3)*1e-6
    q_wet=np.tile((bo==wid)&(bi<nf_air)|np.isin(bo,[x.original_id() for x in obs[1:]]),3)
    q_dry=np.tile((bo==ice_id)|((bo==wid)&(bi>=nf_air)),3)
    field=cKDTree(quad)
    # Three-point face quadrature ranks trial shapes. Only the compared
    # finalists contribute geometry or energy to the acceptance criterion.
    uv,uf,_,_=unpack(mf.Manifold.sphere(1.,20))
    sphere_p=uv[uf]*1e3
    scenter=sphere_p.mean(1)
    sn=np.cross(sphere_p[:,1]-sphere_p[:,0],sphere_p[:,2]-sphere_p[:,0])/2
    yaw=np.deg2rad(axis)
    direction=np.array([np.cos(yaw),np.sin(yaw)])
    transverse=np.array([-direction[1],direction[0]])
    sph=mf.Manifold.sphere(1.,smooth_n)
    sphere_volume=sph.volume()
    def sample(anchor,elong,flat,ret=False):
        pos=anchor*1e3
        def primitive(rad):
            return sph.scale((rad*elong,rad,rad*flat)).rotate((0.,0.,axis)).translate(tuple(pos))
        def difference(rad):
            s=primitive(rad)
            return s-blockers
        rad0=rf*1e3/(elong*flat)**(1/3)
        relative=quad-pos
        r2=(relative[:,:2]@direction/elong)**2+(relative[:,:2]@transverse)**2
        def available(r):
            half=flat*np.sqrt(np.maximum(0,r*r-r2))
            occupied=np.dot(wq,np.clip(relative[:,2]+half,0,2*half))
            return sphere_volume*r**3*elong*flat-occupied
        qlo=rad0*.5;qhi=rad0*1.9
        while available(qhi)<mmV:qhi*=1.4
        rad=brentq(lambda r:available(r)-mmV,qlo,qhi,xtol=1e-7)
        if not ret:
            ds=np.array([rad*elong,rad,rad*flat])
            cs=scenter*ds
            cp=pos+np.column_stack((cs[:,0]*direction[0]+cs[:,1]*transverse[0],cs[:,0]*direction[1]+cs[:,1]*transverse[1],cs[:,2]))
            near=field.query(cp)[1]
            outdoors=np.sum((cp-quad[near])*bn[near%len(bf)],axis=1)>=0
            plane=np.linalg.norm(sn/ds,axis=1)*np.prod(ds)*1e-6
            cover=r2+(relative[:,2]/flat)**2<rad*rad
            newly_dry=float(q_area[cover&q_dry].sum());former_air=float(q_area[cover&q_wet].sum())
            exposed=float(plane[outdoors].sum())
            energy=GAMMA*(exposed-former_air-np.cos(THETA)*newly_dry)+999.84*9.80665*V*anchor[2]
            return dict(energy_increment_J=energy,open_parts=1,
                        previous_water_area_replaced_m2=former_air,dry_contact_m2=newly_dry,new_volume_m3=V)
        if ret:
            lo=rad*.92;hi=rad*1.08
            while difference(lo).volume()>mmV:lo*=.7
            while difference(hi).volume()<mmV:hi*=1.25
            rad=brentq(lambda r:difference(r).volume()-mmV,lo,hi,xtol=2e-10,rtol=5e-10)
        s=primitive(rad).as_original();free=difference(rad)
        vv,ff,oid,fid=unpack(free);A=areas(vv,ff)
        nd=oid==ice_id;w=oid==wid
        # The freshly occupied cavity replaces previous free water area, while
        # water wetting a dry ice patch pays the Young interfacial difference.
        dry=nd|(w&(fid>=nf_air))
        wet=(w&(fid<nf_air))|np.isin(oid,[q.original_id() for q in obs[1:]])
        outside=~(dry|wet)
        pp=vv[ff];av=np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0]);z=pp[:,:,2]
        grav=float(999.84*9.80665*np.sum(av[:,2]*(z.sum(1)**2+(z*z).sum(1)))/48)
        E=GAMMA*(A[outside].sum()-A[wet].sum()-np.cos(THETA)*A[dry].sum())+grav
        bound=free.bounding_box()
        feat=dict(energy_increment_J=float(E),gravity_increment_J=grav,dry_contact_m2=float(A[dry].sum()),
                  previous_water_area_replaced_m2=float(A[wet].sum()),free_air_m2=float(A[outside].sum()),
                  new_volume_m3=free.volume()*1e-9,scale_radius_m=rad*1e-3,
                  axis_ratio=elong,vertical_ratio=flat,center_m=anchor.tolist(),bounds_mm=list(bound),
                  open_parts=int(sum(z.volume()>mmV*1e-8 for z in free.decompose())))
        if ret:
            edge=ff[:,[0,1,1,2,2,0]].reshape(-1,2)
            key=np.minimum(edge[:,0],edge[:,1]).astype('i8')*len(vv)+np.maximum(edge[:,0],edge[:,1])
            order=np.argsort(key);pair=order.reshape(-1,2)//3
            first,second=pair.T
            hit=(dry[first]&outside[second])|(dry[second]&outside[first])
            first,second=first[hit],second[hit]
            if len(first):
                pa=vv[ff]
                norm=np.cross(pa[:,1]-pa[:,0],pa[:,2]-pa[:,0])
                norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-30)
                angle=np.rad2deg(np.arccos(np.clip(-np.einsum('ij,ij->i',norm[first],norm[second]),-1,1)))
                feat['dry_triple_line_angle_p10_p50_p90_deg']=np.percentile(angle,[10,50,90]).tolist()
            else:feat['dry_triple_line_angle_p10_p50_p90_deg']=[]
            feat['dry_triple_line_edges']=len(first)
        if ret:return s,feat
        return feat
    if hint is not None:
        S,rec=sample(np.asarray(hint['center_m']),hint['axis_ratio'],hint['vertical_ratio'],ret=True)
        if rec['open_parts']==1 and rec['dry_contact_m2']+rec['previous_water_area_replaced_m2']>1e-18:
            # Only shape coordinates seed the repeat. Current occupied support,
            # emitted volume, source areas and absolute energy are recomputed.
            rec.update(anchor_kind=hint['anchor_kind'],trials=1,volume_source_m3=V,
                       flat_competitor_J=None,previous_iteration_warm_start=True)
            rec['separate_local_ice_regions'],rec['resolved_bridge']=bridge_test(S,ice,ice_id)
            return S,rec
    results=[]
    for key,anchor in anchors:
        # Strongly wetting shallow trial and equally funded rounded alternatives.
        for elong,flat in [(1.45,.25),(1.6,.66),(1.35,1.),(2.25,.82)]:
            f=sample(anchor,elong,flat)
            if f['open_parts']>1:continue
            if f['previous_water_area_replaced_m2']+f['dry_contact_m2']<=1e-18:continue
            scaled_cost=f['energy_increment_J']*(V/max(f['new_volume_m3'],1e-30))**(2/3)
            results.append((scaled_cost,key,anchor,elong,flat,f))
    if not results:return None
    best=None
    # Recheck distinct lowest-quadrature contenders by full CSG, volume root
    # and actual S−(I∪W) topology. Infeasible disconnected coatings remain
    # funded at their donors and never stall an unrelated mass reservoir.
    tested=[]
    for pred in sorted(results,key=lambda x:x[0]):
        if len(tested)>=3:break
        prim,info=sample(pred[2],pred[3],pred[4],True)
        if info['open_parts']==1 and info['previous_water_area_replaced_m2']+info['dry_contact_m2']>1e-18:
            tested.append((info['energy_increment_J'],pred,prim,info))
    if not tested:return None
    _,best,p0,f0=min(tested,key=lambda x:x[0])
    if site.get('refine',False):
        outward=a-b;outward[2]=0
        outward/=max(np.linalg.norm(outward),1e-15)
        if best[1]=='rim_b':outward=-outward
        def move(x):
            return best[2]+rf*(x[2]*outward+x[3]*np.array([0.,0.,1.]))
        def obj(x):
            q=sample(move(x),x[0],x[1])
            return q['energy_increment_J']/(GAMMA*rf**2)+(5. if q['open_parts']!=1 else 0.)
        opt=minimize(obj,[best[3],best[4],0,0],method='Powell',
                     bounds=[(.65,3.3),(.12,1.8),(-.72,.6),(-.6,.6)],
                     options={'maxfev':28,'xtol':.025,'ftol':.008})
        anchor=move(opt.x)
        primitive,feat=sample(anchor,opt.x[0],opt.x[1],ret=True)
        if feat['open_parts']!=1 or feat['energy_increment_J']>f0['energy_increment_J']:
            primitive,feat=p0,f0
        feat['continuous_search']=dict(initial_energy_J=f0['energy_increment_J'],evaluations=int(opt.nfev),
                                      offset_in_free_radii=opt.x[2:].tolist())
    else:
        primitive,feat=p0,f0
    feat['anchor_kind']=best[1];feat['trials']=len(results)
    flat_tests=[r for r in results if r[4]==.25]
    if flat_tests:
        flat_best=min(flat_tests,key=lambda x:x[0])
        eqflat=sample(flat_best[2],flat_best[3],flat_best[4],ret=True)[1]
        feat['flat_competitor_J']=eqflat['energy_increment_J']
    else:feat['flat_competitor_J']=None
    feat['volume_source_m3']=V
    feat['separate_local_ice_regions'],feat['resolved_bridge']=bridge_test(primitive,ice,ice_id)
    return primitive,feat


def finalize(mesh,v,t,owner,sites,hints):
    """Attach volume-controlled bodies then rebuild one common two-material boundary."""
    if not sites:return mesh,[],[]
    ice,iid=mesh_manifold(v,t)
    air0=mesh['water_triangles_air'];contact0=mesh['water_triangles_ice']
    W,wid=mesh_manifold(mesh['water_vertices_m'],np.vstack([air0,contact0]))
    prim=[];records=[];infeasible=[]
    strongest=max((s['volume_m3'] for s in sites if s.get('kind')==2),default=0.)
    for site in sites:
        site['refine']=bool(site.get('kind')==2 and site['volume_m3']>=.8*strongest)
        best=try_wrap(site,[W,*prim],ice,iid,W,wid,len(air0),hint=hints.get(site['site_id']))
        if best is not None and site.get('kind')==3 and best[1].get('resolved_bridge') is None:
            best=None
        if best is None:
            infeasible.append(site['site_id'])
            continue
        S,rec=best;prim.append(S);hints[site['site_id']]=rec
        records.append(dict(site=site,**rec))
    if infeasible:return None,records,infeasible
    S=mf.Manifold.batch_boolean(prim,mf.OpType.Add)
    final=W+(S-ice)
    if final.status()!=mf.Error.NoError:raise ValueError(str(final.status()))
    verts,faces,ids,fid=unpack(final)
    original=ids==wid
    contact=(ids==iid)|(original&(fid>=len(air0)))
    air=~contact
    par=np.empty(contact.sum(),dtype='i4')
    inherited=original[contact]
    par[inherited]=mesh['contact_ice_face'][fid[contact][inherited]-len(air0)]
    par[~inherited]=fid[contact][~inherited]
    mask=np.zeros(len(t),bool);mask[par]=True
    # Native dry portions on a newly cut face are supplied explicitly only
    # when the uncut native face has been hidden by that wet contact.
    side=ice-S
    iv,ifa,iowner,ifid=unpack(side)
    retained=iowner==iid
    retained[retained]&=mask[ifid[retained]]&(~mesh['ice_wet'][ifid[retained]])
    dryfaces=ifa[retained];used,inverse=np.unique(dryfaces,return_inverse=True)
    kinds=np.full(air.sum(),2,'i1');src=np.full(air.sum(),-1,'i4')
    from_old=original[air]
    kinds[from_old]=mesh['air_kind'][fid[air][from_old]]
    src[from_old]=mesh['air_source_cell'][fid[air][from_old]]
    for s,rec in zip(prim,records):
        if rec.get('resolved_bridge'):kinds[ids[air]==s.original_id()]=3
    wet_new=dict(water_vertices_m=verts,water_triangles_air=faces[air],water_triangles_ice=faces[contact],
                 contact_ice_face=par,ice_wet=mask,air_kind=kinds,air_source_cell=src,
                 dry_patch_vertices_m=iv[used],dry_patch_triangles=inverse.reshape(-1,3).astype('i4'),
                 dry_patch_source_face=ifid[retained].astype('i4'))
    from contact import fix_winding,ContactPartitionError
    try:
        repaired=fix_winding(wet_new,v,t)
    except ContactPartitionError as err:
        # Candidate must also leave a valid parent-by-parent optical partition.
        # Recredit the incident source and retry the remaining disjoint sites.
        center=v[t[err.parent]].mean(0)
        nearest=min(records,key=lambda r:np.linalg.norm(center-np.array(r['center_m'])))
        return None,records,[nearest['site']['site_id']]
    if records:records[0]['retriangulated_native_contact_faces']=repaired
    return wet_new,records,[]


def tracked(path):
    if not path.exists():raise FileNotFoundError(path)
    items=[]
    with np.load(path) as d:
        for i,s in enumerate(d['site_id']):
            item=dict(site_id=int(s),kind=int(d['kind'][i]),width_um=float(d['width_m'][i]*1e6),
                      axis_deg=float(np.rad2deg(np.arctan2(*d['axis_xy'][i][::-1]))),
                      rim_a_xyz_m=d['rim_a_m'][i].tolist(),rim_b_xyz_m=d['rim_b_m'][i].tolist(),
                      center_m=d['center_m'][i].tolist())
            src={}
            for side in ['upper','lower']:
                b,e=d[side+'_offsets'][i:i+2]
                for field in ['source_node','film_volume_m3','pool_volume_m3','pool_id']:
                    src[side+'_'+field]=d[side+'_'+field][b:e].copy()
            items.append((item,src))
    return items


def with_gap_sites(items,path):
    if not path.exists():return items
    bridges=[];occupied=set()
    for record in json.loads(path.read_text())['sites']:
        source={};keys=set()
        for side,sgn in [('upper',1),('lower',-1)]:
            for field,dtype in [('source_node','i4'),('film_volume_m3','f8'),('pool_volume_m3','f8'),('pool_id','i4')]:
                src=[np.asarray(bank[field],dtype=dtype) for bank in record[side]]
                source[side+'_'+field]=np.concatenate(src) if src else np.empty(0,dtype)
            keys.update((int(a),sgn) for a in source[side+'_source_node'])
        if keys&occupied:continue
        occupied.update(keys)
        d=record['direction_a_to_b'];a=np.asarray(record['rim_a_m']);b=np.asarray(record['rim_b_m'])
        item=dict(site_id=int(record['site_id']),kind=3,width_um=float(record['gap_m']*1e6),
                  axis_deg=float(np.rad2deg(np.arctan2(d[1],d[0]))),rim_a_xyz_m=a.tolist(),rim_b_xyz_m=b.tolist(),
                  center_m=((a+b)/2).tolist())
        bridges.append((item,source))
    for entry in items:
        _,source=entry
        keys={(int(n),side) for prefix,side in [('upper',1),('lower',-1)] for n in source[prefix+'_source_node']}
        if not keys&occupied:bridges.append(entry)
    return bridges
