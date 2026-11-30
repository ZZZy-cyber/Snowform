"""Spectral Beer–Lambert absorption and geometric self-occlusion on the frozen mesh."""
from pathlib import Path
import ctypes
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent

def source_direction(config):
    az, el = np.deg2rad([config["sun_azimuth_deg"], config["sun_elevation_deg"]])
    return np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])


def spectral_table():
    """ASTM G173 direct-normal spectrum normalized over 280–4000 nm."""
    with (HERE/"ice.yml").open() as fp:
        nk = np.array([list(map(float, s.split())) for s in fp if s.strip() and s.lstrip()[0].isdigit()])
    spec = np.loadtxt(HERE/"astm.csv", delimiter=",", skiprows=2)
    wave, dni = spec[:, 0], spec[:, 3]
    k = np.exp(np.interp(np.log(wave/1000.), np.log(nk[:, 0]), np.log(nk[:, 2])))
    alpha = 4*np.pi*k/(wave*1e-9)
    weights = np.empty(len(wave))
    weights[1:-1] = (wave[2:]-wave[:-2])/2
    weights[0], weights[-1] = (wave[1]-wave[0])/2, (wave[-1]-wave[-2])/2
    weights *= dni
    full_dni = float(weights.sum())
    lengths = np.linspace(0., 6e-4, 1201)
    absorption = (-np.expm1(-lengths[:,None]*alpha)) @ (weights/full_dni)
    return lengths, absorption, full_dni


def shadow_lib(out):
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    libpath = out/("shadow"+suffix)
    src = HERE/"project.cpp"
    if not libpath.exists() or libpath.stat().st_mtime < src.stat().st_mtime:
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["c++", "-O3", "-std=c++11", "-fPIC", flag, str(src), "-o", str(libpath)], check=True)
    lib = ctypes.CDLL(str(libpath))
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.depth_map.argtypes = [fp,ip,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                              ctypes.c_int,ctypes.c_int,fp]
    lib.depth_map.restype = None
    return lib


class Exposure:
    def __init__(self, d, config, out):
        self.d, self.config = d, config
        self.s = source_direction(config)
        self.pitch = config["radiation_pixel_um"]*1e-6
        self.lib = shadow_lib(out)
        self.path, self.absorption, self.full_dni = spectral_table()
        n = len(d.xy)
        a,b = d.boundary.T
        self.faces = np.ascontiguousarray(np.vstack((d.tri, d.tri[:,::-1]+n,
                                        np.column_stack((a,b+n,b)),np.column_stack((a,a+n,b+n)))), dtype=np.int32)
        self.face_nodes = self.faces % n
        self.nface = len(d.tri)

    def refresh(self, f):
        d, s, pitch = self.d, self.s, self.pitch
        n, nf = len(f), self.nface
        mid = (d.top+d.bot)*.5
        half = (d.top-d.bot)*(.5*f)
        points = np.column_stack((np.tile(d.xy,(2,1)), np.r_[mid+half,mid-half]))
        u = np.cross([0.,0.,1.],s)
        u /= np.linalg.norm(u)
        v = np.cross(s,u)
        screen = np.ascontiguousarray(points @ np.column_stack((u,v,s)))
        face_valid = np.any(f[self.face_nodes]>0.,axis=1)
        geom = points[self.faces]
        av = np.cross(geom[:,1]-geom[:,0],geom[:,2]-geom[:,0])*.5
        surface = np.linalg.norm(av,axis=1)*face_valid
        projected = av @ s
        candidates = (projected>1e-21) & face_valid
        lo = screen[:,:2].min(axis=0)-pitch
        nu,nv = np.ceil((screen[:,:2].max(axis=0)-lo)/pitch).astype(int)+2
        z = np.full((nv,nu), -np.inf)
        valid_faces = np.ascontiguousarray(self.faces[face_valid])
        self.lib.depth_map(screen,valid_faces,len(valid_faces),pitch,*lo,int(nu),int(nv),z)
        idx = np.flatnonzero(candidates)
        cent = screen[self.faces[idx]].mean(axis=1)
        px = np.rint((cent[:,:2]-lo)/pitch).astype(int)
        cosine = projected[idx]/surface[idx]
        # At a sampled facet centroid a subpixel position error appears along its own depth slope.
        slope = np.sqrt(np.maximum(1.-cosine**2,0.))/np.maximum(cosine,1e-9)
        eps = 0.4e-6 + np.minimum(12e-6, .72*pitch*slope)
        visible = cent[:,2]+eps >= z[px[:,1],px[:,0]]
        cos_r = np.sqrt(1-(1-cosine**2)/1.311**2)
        rs = ((cosine-1.311*cos_r)/(cosine+1.311*cos_r))**2
        rp = ((1.311*cosine-cos_r)/(1.311*cosine+cos_r))**2
        weight = projected[idx]*visible*(1-(rs+rp)/2)
        nodes = self.face_nodes[idx].T
        def scatter(values, ind=nodes):
            return sum(np.bincount(k,weights=values/3,minlength=n) for k in ind)
        self.sw_area = scatter(weight)
        path_numerator = scatter(weight/cos_r)
        self.optical_path_factor = np.divide(path_numerator,self.sw_area,out=np.ones(n),where=self.sw_area>0)
        self.air_area = scatter(surface[:nf],self.face_nodes[:nf].T) + scatter(surface[2*nf:],self.face_nodes[2*nf:].T)
        self.snow_area = scatter(surface[nf:2*nf],self.face_nodes[nf:2*nf].T)
        self.radiative_area = self.air_area+self.snow_area
        self.interface_area = self.radiative_area.copy()
        return dict(projected_unshadowed_m2=float(projected[idx].sum()),
                    illuminated_projected_m2=float(projected[idx][visible].sum()),
                    shadowed_fraction=float(1-projected[idx][visible].sum()/projected[idx].sum()),
                    incident_weight_after_fresnel_m2=float(self.sw_area.sum()),
                    depth_pixel_m=pitch)

    def effective_area(self, fraction):
        length = self.d.h*fraction*self.optical_path_factor
        return self.sw_area*np.interp(length,self.path,self.absorption)
