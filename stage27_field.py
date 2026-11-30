"""Reference-space correlated dry-snow material properties. Positions and lengths are in SI."""
import copy
from functools import lru_cache
from pathlib import Path
import tomllib
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
CARD = tomllib.loads((ROOT/'materials/dry_snow_series.toml').read_text())
BULK = tomllib.loads((ROOT/CARD['compression']).read_text())
ICE = CARD['ice_density']
LOCK = BULK['pore_collapse']['locking_density_kg_m3']
VERSION = 'snow-field-1'
MODES = ('uniform','ft','ft_gc','full')
UNITS = dict(rho0='kg/m3', E='Pa', nu='1', ft='Pa', c='Pa', mu='1', Gc='J/m2', phi0='1',
             alpha_limit='1', A='1', defect_factor='1', gc_defect_factor='1', cap='Pa', H='Pa')
# Fourier quadrature is sampled once in material coordinates. A pair of independent
# normal coefficients for every frequency gives an exactly stationary Gaussian
# field with a finite, explicitly recoverable covariance.
FREQUENCIES = ndtri(qmc.Sobol(2, scramble=True, seed=27041).random_base2(7))
COUNT = len(FREQUENCIES)

@lru_cache(maxsize=256)
def coefficients(seed, material, layer):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(material), int(layer)]))
    return tuple(rng.normal(size=(COUNT,4))/np.sqrt(COUNT) for _ in range(2))

def rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s],[s,c]])

def layer_constants(rho):
    r=rho/ICE
    E=CARD['young_prefactor_pa']*r**CARD['young_exponent']
    ft=CARD['tensile_prefactor_pa']*r**CARD['tensile_exponent']
    toughness=CARD['toughness_prefactor_pa_sqrt_m']*r**CARD['toughness_exponent']
    nu=BULK['pile']['poisson']
    return dict(rho0=rho,E=E,nu=nu,ft=ft,c=ft,mu=.4,Gc=toughness**2*(1-nu**2)/E,
                cap=BULK['pile']['cap_pa'],H=BULK['pore_collapse']['hardening_ratio']*E)

class SnowMaterialField:
    """Bind direction and weak zones to the material at X. No mutable solver histories."""
    def __init__(self,seed=27,mode='uniform',lengths_m=(.035,.015),amplitude=.28,defects=(),
                 origin_m=(0.,0.),angle_rad=0.,anisotropy=0.,layers=None,corr_ft_gc=.72):
        self.seed=int(seed)
        self.mode=mode
        self.lengths_m=np.asarray(lengths_m,dtype=float)
        self.amplitude=float(amplitude)
        self.origin_m=np.asarray(origin_m,dtype=float)
        self.angle_rad=float(angle_rad)
        self.anisotropy=float(anisotropy)
        self.corr_ft_gc=float(corr_ft_gc)
        if mode not in MODES or not (0<=self.seed<2**32) or not (0<=self.amplitude<1):
            raise ValueError('unknown field mode, negative seed or amplitude outside [0,1)')
        if not -1<=self.corr_ft_gc<=1 or not 0<=self.anisotropy<1:
            raise ValueError('invalid correlation or directional amplitude')
        if self.origin_m.shape!=(2,) or not np.isfinite(self.origin_m).all() or not np.isfinite(self.angle_rad):
            raise ValueError('finite 2D material pose required')
        if self.lengths_m.shape!=(2,) or not np.all(np.isfinite(self.lengths_m)&(self.lengths_m>0)):
            raise ValueError('two positive physical correlation lengths required')
        if layers is None:layers={0:{'rho0':279.},1:{'rho0':100.}}
        self.layers={}
        self.scales={}
        for key,overrides in layers.items():
            k=int(key)
            pars=layer_constants(float(overrides.get('rho0',279.)))
            pars.update(overrides)
            rho=pars['rho0']
            if not all(np.isfinite(pars[x]) and pars[x]>0 for x in ('rho0','E','ft','c','Gc','cap','H')) or not 0<=pars['mu'] or not -1<pars['nu']<.5:
                raise ValueError('invalid local material card')
            if rho>=LOCK or (mode=='full' and rho*(1+.20*self.amplitude)>=LOCK):
                raise ValueError('initial densities must remain below permanent packing limit')
            L=np.asarray(pars.get('lengths_m',self.lengths_m));a=pars.get('amplitude',amplitude)
            if L.shape!=(2,) or not np.all(np.isfinite(L)&(L>0)) or not 0<=a<1:
                raise ValueError('invalid layer correlation law')
            if mode=='full' and rho*(1+.20*a)>=LOCK:
                raise ValueError('layer density interval overlaps packing limit')
            self.layers[k]=pars
        self.defects=[]
        for raw in defects:
            d=dict(raw)
            for key in ('center_m','radii_m'):
                d[key]=np.asarray(d[key],dtype=float)
                if d[key].shape!=(2,) or not np.isfinite(d[key]).all():raise ValueError(key)
            if np.any(d['radii_m']<=0):raise ValueError('positive elliptical length required')
            for key in ('ft_factor','gc_factor'):
                d[key]=float(d.get(key,1.))
                if not 0<d[key]<=1:raise ValueError(key)
            d['angle_rad']=float(d.get('angle_rad',0.))
            if not np.isfinite(d['angle_rad']):raise ValueError('invalid defect angle')
            self.defects.append(d)

    def material_points(self,X):
        a=np.asarray(X,dtype=float)
        if a.shape[-1:]!=(2,) or not np.isfinite(a).all():raise ValueError('finite world X[...,2] required')
        return (a-self.origin_m)@rotation(self.angle_rad)

    def latent(self,U,material_id=0,layer_id=0):
        """Four independent latent fields sampled in local material coordinates."""
        u=np.asarray(U,dtype=float);shape=u.shape[:-1]
        p=self.layers[int(layer_id)]; L=np.asarray(p.get('lengths_m',self.lengths_m))
        flat=((u.reshape(-1,2)@rotation(p.get('fabric_angle_rad',0.)))/L)
        a,b=coefficients(self.seed,material_id,layer_id)
        g=np.empty((len(flat),4))
        # Explicit two products avoid changing execution time with unrelated BLAS threading.
        for start in range(0,len(flat),2048):
            q=flat[start:start+2048]
            phase=q[:,:1]*FREQUENCIES[:,0]+q[:,1:]*FREQUENCIES[:,1]
            g[start:start+len(q)]=np.cos(phase)@a+np.sin(phase)@b
        return g.reshape(*shape,4)

    def evaluate(self,X,material_id=0,layer_id=0):
        U=self.material_points(X);shape=U.shape[:-1];u=U.reshape(-1,2)
        mat,layer=[np.broadcast_to(np.asarray(k),shape).ravel() for k in (material_id,layer_id)]
        if any(np.any(v!=v.astype(int)) or np.any(v<0) for v in (mat,layer)):
            raise ValueError('material and layer IDs must be nonnegative integers')
        ret={k:np.empty(len(u)) for k in UNITS if k!='A'};A=np.empty((len(u),2,2))
        for mid,lid in np.unique(np.stack([mat,layer],axis=1),axis=0):
            k=int(lid);p=self.layers[k];take=(mat==mid)&(layer==lid);v=u[take]
            a=float(p.get('amplitude',self.amplitude))
            a=0. if self.mode=='uniform' else a
            g=self.latent(v,int(mid),k) if a else np.zeros((len(v),4))
            ftfac=np.ones(len(v));gcfac=np.ones(len(v))
            for d in self.defects:
                if 'layer_id' in d and d['layer_id']!=lid:continue
                if 'material_id' in d and d['material_id']!=mid:continue
                r=(v-d['center_m'])@rotation(d['angle_rad'])/d['radii_m']
                w=np.exp(-.5*np.sum(r*r,axis=1))
                ftfac*=1-(1-d['ft_factor'])*w
                gcfac*=1-(1-d['gc_factor'])*w
            density_ratio=1+.20*a*np.tanh(g[:,2]) if self.mode=='full' else np.ones(len(v))
            rho=p['rho0']*density_ratio
            he=(1+.45*a*np.tanh(.7*g[:,0]+np.sqrt(.51)*g[:,3])) if self.mode=='full' else 1.
            E=p['E']*density_ratio**CARD['young_exponent']*he
            strfac=1+a*np.tanh(g[:,0])
            gcf=1.
            if self.mode in ('ft_gc','full'):
                w=self.corr_ft_gc
                gcf=1+a*np.tanh(w*g[:,0]+np.sqrt(1-w*w)*g[:,1])
            ft=p['ft']*density_ratio**CARD['tensile_exponent']*strfac*ftfac
            gc=p['Gc']*density_ratio**(2*CARD['toughness_exponent']-CARD['young_exponent'])*gcfac*gcf
            cohesion=p['c']*(density_ratio**CARD['tensile_exponent']*strfac if self.mode=='full' else 1.)
            scale=self.scales.get((int(mid),k),(1.,1.))
            raw=dict(rho0=rho,E=E,nu=p['nu'],ft=ft*scale[0],c=cohesion,mu=p['mu'],Gc=gc*scale[1],
                     cap=p['cap'],H=p['H'],alpha_limit=np.log(LOCK/rho),phi0=1-rho/ICE,
                     defect_factor=ftfac,gc_defect_factor=gcfac)
            for name,value in raw.items():ret[name][take]=value
            R=rotation(self.angle_rad+p.get('fabric_angle_rad',0.))
            # Rank-one tensor along bedding. Normal-dependent resistance is
            # weakest across the bedding when the directional amplitude is positive.
            A[take]=np.outer(R[:,0],R[:,0])
        out={k:val.reshape(shape) for k,val in ret.items()};out['A']=A.reshape(*shape,2,2)
        return out

    __call__=evaluate

    def directional(self,X,n,material_id=0,layer_id=0):
        a=self.evaluate(X,material_id,layer_id)
        n=np.asarray(n,dtype=float);norm=np.linalg.norm(n,axis=-1,keepdims=True)
        if not np.isfinite(norm).all() or np.any(norm==0):raise ValueError('finite nonzero normals required')
        n=n/norm;factor=1+self.anisotropy*(2*np.einsum('...i,...ij,...j->...',n,a['A'],n)-1)
        return a['ft']*factor,a['Gc']*factor

    def normalized(self,X_ref,weights=None,material_id=0,layer_id=0):
        """Restore each reference layer's mean ft and Gc on ONE pinned physical support."""
        obj=copy.copy(self);obj.scales={}
        raw=obj(X_ref,material_id,layer_id);s=raw['ft'].shape
        mat,lid=[np.broadcast_to(k,s) for k in (material_id,layer_id)]
        w=np.ones(s) if weights is None else np.broadcast_to(weights,s)
        if not np.all(np.isfinite(w)&(w>0)):raise ValueError('positive reference volumes required')
        for m,l in np.unique(np.stack((mat.ravel(),lid.ravel()),axis=1),axis=0):
            use=(mat==m)&(lid==l)
            obj.scales[(int(m),int(l))]=tuple(self.layers[int(l)][key]/np.average(raw[key][use],weights=w[use]) for key in ('ft','Gc'))
        return obj

    def definition(self):
        """JSON-compatible physical definition, including weak zones and immutable spectral basis."""
        return dict(version=VERSION,seed=self.seed,mode=self.mode,origin_m=self.origin_m.tolist(),
                    angle_rad=self.angle_rad,amplitude=self.amplitude,lengths_m=self.lengths_m.tolist(),
                    anisotropy=self.anisotropy,corr_ft_gc=self.corr_ft_gc,
                    layers={str(k):{n:(np.asarray(v).tolist() if isinstance(v,(np.ndarray,tuple)) else v)
                                     for n,v in p.items()} for k,p in self.layers.items()},
                    defects=[{n:(v.tolist() if isinstance(v,np.ndarray) else v) for n,v in d.items()} for d in self.defects],
                    layer_mean_scales={f'{m}/{l}':list(v) for (m,l),v in self.scales.items()},units=UNITS)

    @classmethod
    def from_definition(cls,definition):
        if definition['version']!=VERSION:
            raise ValueError('unsupported material-field definition')
        keys=('seed','mode','lengths_m','amplitude','defects','origin_m','angle_rad','anisotropy','layers','corr_ft_gc')
        field=cls(**{k:definition[k] for k in keys})
        for key,v in definition.get('layer_mean_scales',{}).items():
            pair=tuple(map(int,key.split('/')))
            if len(pair)!=2 or len(v)!=2 or not np.all(np.isfinite(v)&(np.asarray(v)>0)):
                raise ValueError('invalid layer normalization')
            field.scales[pair]=tuple(v)
        return field

def initial_quadrature(field,X,volume0_m3,material_id=0,layer_id=0,gravity_m_s2=(0.,-9.81)):
    """Initial mass, void volume and mass moments for non-overlapping physical volumes."""
    X=np.asarray(X,dtype=float);V=np.broadcast_to(volume0_m3,X.shape[:-1]);g=np.asarray(gravity_m_s2)
    if g.shape!=(2,) or not np.isfinite(g).all() or not np.all(np.isfinite(V)&(V>0)):
        raise ValueError('finite gravity and positive reference volumes required')
    state=field(X,material_id,layer_id)
    mass=state['rho0']*V
    return dict(particle_mass_kg=mass,ice_volume0_m3=mass/ICE,pore_volume0_m3=V*state['phi0'],
                weight_N=mass[...,None]*g,center_of_mass_m=np.average(X.reshape(-1,2),axis=0,weights=mass.ravel()))
