"""Volume-constrained capillary relaxation at certified water-water Boolean seams."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def packed_edges(f,n):
    e=np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1).reshape(-1,2)
    k=np.min(e,axis=1).astype('i8')*n+np.max(e,axis=1)
    q=np.argsort(k);begin=np.r_[0,1+np.flatnonzero(np.diff(k[q]))]
    num=np.diff(np.r_[begin,len(k)])
    return e,q,begin,num


def smooth_seams(mesh,ice,it):
    from obstacle import clearance
    from subdivide import refine
    original=mesh
    mesh,found=refine(mesh)
    if not found:return {}
    air=mesh['water_triangles_air'];wet=mesh['water_triangles_ice'];vraw=mesh['water_vertices_m']
    fresh=mesh['air_source_cell']<0
    if not fresh.any():return {}
    # Native and cut free sheets share exact 3D vertices. Operate only on the
    # union patch, expressed in micrometres, while all solid contact vertices stay fixed.
    old=np.unique(air[~fresh]);new=np.unique(air[fresh]);seam=np.intersect1d(old,new)
    active_vertices=np.zeros(len(vraw),bool);active_vertices[seam]=True
    for _ in range(3):
        ids=air[np.any(active_vertices[air],axis=1)]
        active_vertices[ids]=True
    active_vertices[new]=True
    contact=np.zeros(len(vraw),bool);contact[wet]=True
    active_vertices[contact]=False
    selection=np.flatnonzero(np.any(active_vertices[air],axis=1))
    if not len(selection):return {}
    vs,inv=np.unique(air[selection],return_inverse=True);f=inv.reshape(-1,3).astype('i4')
    act=active_vertices[vs];init=vraw[vs]*1e6
    e,idx,beg,num=packed_edges(f,len(vs))
    ue=e[idx[beg]];both=ue[np.all(act[ue],axis=1)]
    if not len(both):return {}
    C=sparse.coo_matrix((np.ones(len(both),bool),(both[:,0],both[:,1])),shape=(len(vs),)*2)
    _,groups=connected_components(C,directed=False)
    gmap,gr=np.unique(groups[act],return_inverse=True);g=np.zeros(len(vs),'i4');g[act]=gr;ng=len(gmap)
    # Each moving component owns all its incident free faces. Distinct active
    # vertices of a triangle are connected by its edges and therefore agree.
    fi=g[f[np.arange(len(f)),np.argmax(act[f],axis=1)]]
    origins=np.column_stack([np.bincount(g[act],weights=init[act,j],minlength=ng) for j in range(3)])/np.bincount(g[act])[:,None]
    zref=origins[fi]
    def data(p):
        q=p[f];a,b,c=q.transpose(1,0,2);av=np.cross(b-a,c-a);ss=np.linalg.norm(av,axis=1)
        u=av/np.maximum(ss,1e-24)[:,None]
        s=q-zref[:,None,:]
        vol=np.bincount(fi,weights=np.sum(s[:,0]*np.cross(s[:,1],s[:,2]),axis=1)/6,minlength=ng)
        z=q[:,:,2]
        gravity=999.84*9.80665/.0756*1e-12 * np.sum(av[:,2]*(z.sum(1)**2+(z*z).sum(1)))/48
        return q,av,u,ss,vol,ss.sum()/2+gravity
    def volume_direction(av):
        # For an interior free vertex, the derivative of closed volume is the
        # sum of its incident oriented area vectors divided by three.
        du=sum(np.column_stack([np.bincount(f[:,i],weights=av[:,j]/6,minlength=len(vs))
                                for j in range(3)]) for i in range(3))
        magnitude=np.linalg.norm(du,axis=1)
        return magnitude,du/np.maximum(magnitude,1e-22)[:,None]
    q,av,u,ss,vol0,E0=data(init)
    maxedge=np.maximum.reduce([np.linalg.norm(q[:,(j+1)%3]-q[:,j],axis=1) for j in range(3)])
    altitude=ss/np.maximum(maxedge,1e-16)
    trust=np.full(len(vs),np.inf)
    np.minimum.at(trust,f.ravel(),np.repeat(altitude,3))
    def restore_volume(p,d,basevol):
        for _ in range(12):
            q,av,u,ss,vol,_=data(p)
            err=basevol-vol
            if abs(err).max(initial=0)<3e-7:return p
            vv,normal=volume_direction(av)
            rate=np.bincount(g[act],(vv*np.sum(normal*d,axis=1))[act],minlength=ng)
            correction=np.divide(err,rate,out=np.zeros_like(err),where=abs(rate)>1.e-12)
            p[act]+=d[act]*correction[g[act],None]
        return p
    def edge_angles(u):
        pair=beg[num==2];ia=idx[pair]//3;ib=idx[pair+1]//3
        join=fresh[selection[ia]]!=fresh[selection[ib]]
        aa=np.rad2deg(np.arccos(np.clip(np.sum(u[ia[join]]*u[ib[join]],axis=1),-1,1)))
        return [float(x) for x in np.percentile(aa,[50,90,95,99])] if len(aa) else []
    before=edge_angles(u)
    from obstacle import Sweep
    from fillet import ramp
    collider=Sweep(ice,it)
    self_collider=Sweep(vraw,air)
    face_clear=clearance(ice,it,init[f]*1e-6,35e-6)*1e6
    free=np.full(len(vs),np.inf);np.minimum.at(free,f.ravel(),np.repeat(face_clear,3))
    _,d0=volume_direction(av)
    def score(norm,p):
        pair=beg[num==2];a=idx[pair]//3;b=idx[pair+1]//3;keep=fresh[selection[a]]!=fresh[selection[b]]
        a=a[keep];b=b[keep];edge=e[idx[pair[keep]]]
        length=np.linalg.norm(p[edge[:,0]]-p[edge[:,1]],axis=1)
        theta=np.arccos(np.clip(np.sum(norm[a]*norm[b],axis=1),-1,1))
        return float(np.dot(length,theta*theta)/length.sum())
    base_score=score(u,init)
    def group_energy(p):
        q,av,n,ss,_,_=data(p);z=q[:,:,2]
        pot=999.84*9.80665/.0756*1e-12*av[:,2]*(z.sum(1)**2+np.sum(z*z,axis=1))/48
        return np.bincount(fi,weights=.5*ss+pot,minlength=ng)
    def group_angles(p,n):
        both=beg[num==2];fa=idx[both]//3;fb=idx[both+1]//3;join=fresh[selection[fa]]!=fresh[selection[fb]]
        tij=e[idx[both[join]]];la=np.linalg.norm(p[tij[:,0]]-p[tij[:,1]],axis=1)
        theta=np.arccos(np.clip(np.sum(n[fa[join]]*n[fb[join]],axis=1),-1,1))
        return np.bincount(fi[fa[join]],la*theta*theta,minlength=ng)/np.maximum(np.bincount(fi[fa[join]],la,minlength=ng),1e-12)
    eg0=group_energy(init);bestq=group_angles(init,u)
    winning=init.copy();win_width=np.zeros(ng);repairs=0;nrisk=0
    pair=beg[num==2];fa=idx[pair]//3;fb=idx[pair+1]//3;edges=e[idx[pair]]
    original_angle=np.rad2deg(np.arccos(np.clip(np.sum(u[fa]*u[fb],axis=1),-1,1)))
    a_new=fresh[selection[fa]];b_new=fresh[selection[fb]]
    inside=(a_new==b_new)&(np.linalg.norm(init[edges[:,0]]-init[edges[:,1]],axis=1)>.3)
    limit=np.maximum(np.where(a_new,24.,35.),original_angle+3.)
    from scipy.spatial import cKDTree
    for width in (2.,4.,7.,11.):
        trial_shift=ramp(mesh,vs,f,selection,init,fresh,w=width);trial_shift[~act]=0.
        # Debit the displacement of the exterior fillet on its own connected
        # free surface with available solid clearance, not from another body.
        restore=np.where(act,np.minimum.reduce([trust,np.maximum(free-1.,0.),np.full(len(free),6.)]),0.)
        restore[np.linalg.norm(trial_shift,axis=1)>.02]=0.
        for repair in range(44):
            trial=restore_volume(init+trial_shift,d0*restore[:,None],vol0)
            q2,av2,n2,ss2,V2,E2=data(trial)
            moved=np.linalg.norm(trial[f]-init[f],axis=2).max(1)
            inverted=np.einsum('ij,ij->i',av2,av)<.00001*ss**2
            risky=(moved>face_clear-.0005)&(moved>1.e-7)
            collisions=np.zeros(len(f),'?')
            if risky.any():collisions[risky]=collider(init[f[risky]]*1e-6,trial[f[risky]]*1e-6)
            unsafe=inverted|collisions
            current=np.rad2deg(np.arccos(np.clip(np.sum(n2[fa]*n2[fb],axis=1),-1,1)))
            rough=inside&(current>limit+.1)
            if not unsafe.any() and not rough.any():
                updated=vraw.copy();updated[vs]=trial*1e-6
                changing=moved>1e-7
                unsafe[changing]=self_collider.liquid_crossings(updated,selection[changing],moved.max(initial=0)*1e-6)
                if not unsafe.any():break
            blocked=np.unique(f[unsafe]);trial_shift[blocked]=0.;restore[blocked]=0.
            if rough.any():
                target=np.unique(np.r_[f[fa[rough]].ravel(),f[fb[rough]].ravel()])
                # Regularize displacement in a neighborhood, so reducing an
                # artificial interior fold does not create one on its next edge.
                dist=cKDTree(init[target]).query(init)[0]
                taper=.48+.52*np.clip(dist/7.,0.,1.)
                trial_shift*=taper[:,None]
                restore*=taper
        dv=np.abs(V2-vol0)
        value=score(n2,trial)
        if __import__('os').environ.get('SNOWFORM_JUNCTION_DEBUG'):
            print('fillet',width,'E',E2-E0,'weighted angle score',value/base_score,'blocked',unsafe.sum(),'dv',dv.max(initial=0),flush=True)
        sq=group_angles(trial,n2)
        good=(dv<2e-5)&(group_energy(trial)<eg0-1e-8)&(sq<bestq-1e-8)
        good[fi[unsafe]]=False;good[fi[fa[rough]]]=False
        if good.any():
            below=act&good[g]
            winning[below]=trial[below]
            bestq[good]=sq[good];win_width[good]=width
            repairs=max(repairs,repair+1);nrisk+=int(risky.sum())
    if np.any(win_width):
        # Changing the winning width separately in two close neighborhoods
        # needs a final simultaneous sweep before accepting that combination.
        for _ in range(5):
            moved=np.linalg.norm(winning[f]-init[f],axis=2).max(1)
            changing=moved>1e-7;unsafe=np.zeros(len(f),bool)
            if not changing.any():break
            updated=vraw.copy();updated[vs]=winning*1e-6
            unsafe[changing]=self_collider.liquid_crossings(updated,selection[changing],moved.max()*1e-6)
            if not unsafe.any():break
            rejected=np.unique(fi[unsafe]);win_width[rejected]=0.
            reset=act&np.isin(g,rejected);winning[reset]=init[reset]
        if win_width.any() and not unsafe.any():
            _,_,normal,_,vol,Et=data(winning);dv=abs(vol-vol0)
            value=score(normal,winning)
            original.update(mesh);original['water_vertices_m']=updated
            return dict(steps=repairs,constraint_sweeps=repairs,fillet_width_m=float(np.median(win_width[win_width>0])*1e-6),
                per_patch_widths_um=win_width.tolist(), solved_patches=int(np.count_nonzero(win_width)),
                candidate_patches=int(ng),swept_contact_intersections=0,swept_nonadjacent_water_intersections=0,
                tested_swept_triangles=nrisk,refined_free_faces=int(len(air)),
                free_energy_change_J=float((Et-E0)*.0756e-12),
                max_patch_volume_error_m3=float(dv.max(initial=0)*1e-18),
                moving_vertices=int(act.sum()),max_displacement_m=float(np.linalg.norm(winning-init,axis=1).max()*1e-6),
                maximum_new_smooth_face_fold_deg=24.,length_weighted_squared_angle_before=base_score,length_weighted_squared_angle_after=value,
                seam_edges_angles_before_deg=before,seam_edges_angles_after_deg=edge_angles(normal))
    return dict(steps=0,reason='trials failed solid obstacle or volume constraint',seam_edges_angles_before_deg=before)
