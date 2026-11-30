"""Forward spectral flux transport into a world-space XY receiver, using Embree."""
import argparse,json
import numpy as np
from numpy.random import default_rng
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from spectral_caustics import OUT,AIR,STONE,encounter,coefficients,color_weights,day,NAMES

from configuration import CHIPPED,SOLAR_DEG,WINDOW_X,WINDOW_CENTER_Y,WINDOW_CENTER_Z,WINDOW_WIDTH_Y,WINDOW_HEIGHT,SHADE_TRANSMISSION

def trace(geometry,photons,step,side,seed,source=None):
    if CHIPPED and source is None:
        from scipy.ndimage import map_coordinates
        base,base_rgb,w,whole=trace(geometry,photons,step,side,seed,'broad')
        detail,detail_rgb,w,slit=trace(geometry,photons,step,side,seed,'slit')
        # Uniform receiver footprint. Preserve the integrated broad field by repetition.
        scale=detail.shape[2]//base.shape[2]
        total=SHADE_TRANSMISSION*np.repeat(base,scale,axis=2)+(1-SHADE_TRANSMISSION)*detail
        stats=dict(whole)
        for k in ['incident_W','absorbed','escaped','direct','specular','terminated','interface_error','balance_residual_W']:
            stats[k]=SHADE_TRANSMISSION*whole[k]+(1-SHADE_TRANSMISSION)*slit[k]
        stats.update(packets=whole['packets']+slit['packets'],source_components=[whole,slit],solar_angle_deg=SOLAR_DEG,receiver_dimensions_px=list(total.shape[1:]))
        return total,np.einsum('khw,kc->hwc',total,color_weights(w)),w,stats

    z=np.load(geometry) if not isinstance(geometry,dict) else geometry
    scene=EmbreeScene();mesh=TriangleMesh(scene,z['v'],z['f'].astype('i'))
    inside,outside=z['inside'],z['outside']
    wl=np.arange(380,781,step);n,alpha=coefficients(wl)
    pdf=np.interp(wl,*day.T);pdf[[0,-1]]*=.5;pdf/=pdf.sum()
    theta,az=np.radians(SOLAR_DEG)
    d0=np.array([-np.sin(theta)*np.cos(az),-np.sin(theta)*np.sin(az),-np.cos(theta)])
    e1=np.array([-np.sin(az),np.cos(az),0]);e2=np.cross(d0,e1)
    nx=side*(max(1,round(1536/side)) if source=="slit" else 1)
    field=np.zeros((len(wl),side,nx),dtype=np.float32);rng=default_rng(seed)
    stats=dict(absorbed=0.,escaped=0.,direct=0.,specular=0.,terminated=0.,interface_error=0.)
    crossings=np.zeros((5,6),int)
    # Source plane perpendicular to the axis. E_normal = 1 W/m² integrated over visible bands.
    # Only rays intersecting the optical assembly can contribute to its caustic.
    # Project its world bounds onto the solar aperture, including a margin for the solar disc.
    pts=z['v'][np.unique(z['f'][inside!=STONE])]-[0,0,.08]
    aperture=np.column_stack((pts@e1,pts@e2))
    lower=aperture.min(0)-.005;upper=aperture.max(0)+.005
    width=upper-lower;source_area=float(np.prod(width))
    if source=="slit":source_area=WINDOW_WIDTH_Y*WINDOW_HEIGHT*abs(d0[0])
    bundles=max(1,photons//len(wl));photons=bundles*len(wl)
    from scipy.stats import qmc
    sampler=qmc.Sobol(5,scramble=True,seed=seed)
    for start in range(0,bundles,2048):
        count=min(2048,bundles-start);num=count*len(wl)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning);sample=np.repeat(sampler.random(count),len(wl),axis=0)
        uv=lower+sample[:,:2]*width
        p=np.array([0,0,.08])-.5*d0+uv[:,:1]*e1+uv[:,1:]*e2
        angle=sample[:,2]*2*np.pi
        cosangle=1-sample[:,3]*(1-np.cos(np.radians(.53/2)))
        d=cosangle[:,None]*d0+np.sqrt(1-cosangle**2)[:,None]*(np.cos(angle)[:,None]*e1+np.sin(angle)[:,None]*e2)
        if source=="slit":
            p=np.column_stack((np.full(num,WINDOW_X),WINDOW_CENTER_Y+(sample[:,0]-.5)*WINDOW_WIDTH_Y,WINDOW_CENTER_Z+(sample[:,1]-.5)*WINDOW_HEIGHT))
        k=np.tile(np.arange(len(wl)),count);ident=np.repeat(np.arange(start,start+count,dtype=np.uint32),len(wl));power=source_area/bundles*pdf[k];medium=np.zeros(num,'i1')
        for bounce in range(40):
            if not len(p):break
            hit=scene.run(p.astype('f'),d.astype('f'),output=1)
            ids=hit['primID'];valid=ids>=0
            stats['escaped']+=power[~valid].sum()
            d,k,power,medium=d[valid],k[valid],power[valid],medium[valid]
            dist=hit['tfar'][valid];p=p[valid]+dist[:,None]*d
            trans=np.exp(-alpha[medium,k]*dist);stats['absorbed']+=np.sum(power*(1-trans));power*=trans
            ident=ident[valid];ids=ids[valid];normal=hit['Ng'][valid].astype(float);normal/=np.linalg.norm(normal,axis=1)[:,None]
            enter=np.sum(normal*d,axis=1)<0
            target=np.where(enter,inside[ids],outside[ids])
            prev=np.where(enter,outside[ids],inside[ids])
            normal[~enter]*=-1
            receiver=(target==STONE)|(inside[ids]==STONE)
            # Both coincident choices at the stone / tank underside terminate on stone.
            invalid=(medium!=prev)&~receiver
            stats['interface_error']+=power[invalid].sum()
            np.add.at(crossings,(medium[~invalid],target[~invalid]),1)
            stats['specular' if bounce else 'direct']+=power[receiver].sum()
            if bounce:
                ij=((p[receiver,:2]/[.60,.50]+.5)*[nx,side]).astype(int).clip([0,0],[nx-1,side-1])
                np.add.at(field,(k[receiver],ij[:,1],ij[:,0]),power[receiver])
            use=~(receiver|invalid)
            p,d,k,power,medium,normal,target=[a[use] for a in (p,d,k,power,medium,normal,target)]
            refl,refr,R=encounter(d,normal,n[medium,k],n[target,k])
            ident=ident[use]
            bits=ident^np.uint32(((bounce+1)*2654435761+seed)%2**32)
            bits=(bits^(bits>>16))*np.uint32(0x7feb352d);bits=(bits^(bits>>15))*np.uint32(0x846ca68b)
            reflected=((bits^(bits>>16)).astype(float)+.5)/2**32<R;d=np.where(reflected[:,None],refl,refr)
            medium=np.where(reflected,medium,target)
            p+=d*2e-7
        stats['terminated']+=power.sum() if len(p) else 0.
    area=.60*.50/(side*nx)
    # Unit-sum separable reconstruction kernel, ~one receiver texel; reflect
    # at the finite receiver edge to preserve deposited energy.
    from scipy.ndimage import convolve1d
    tent=np.array([1.,4.,1.])/6
    E=convolve1d(convolve1d(field,tent,axis=1,mode='reflect'),tent,axis=2,mode='reflect')/area
    rgb=np.einsum('khw,kc->hwc',E,color_weights(wl))
    stats.update(incident_W=source_area,balance_residual_W=source_area-sum(stats.values()),pixels=side,
                 packets=photons,step_nm=step,surface_events=crossings.tolist(),media=NAMES)
    return E,rgb,wl,stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--photons',type=int,default=2000000);p.add_argument('--step',type=int,choices=(5,10),default=10)
    p.add_argument('--side',type=int,default=128);p.add_argument('--name',default='release_caustic')
    args=p.parse_args()
    E,rgb,wl,stats=trace(OUT/'interfaces.npz',args.photons,args.step,args.side,611)
    np.savez_compressed(OUT/(args.name+'.npz'),E_band_W_m2=E.astype('f4'),linear_rgb=rgb.astype('f4'),wavelength_nm=wl,
                        extent_xy_m=[-.30,.30,-.25,.25])
    (OUT/(args.name+'.json')).write_text(json.dumps(stats,indent=2))
