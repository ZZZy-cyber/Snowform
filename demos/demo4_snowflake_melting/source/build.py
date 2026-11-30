"""Generate the closed optical boundary, matching finite volumes and an initial cache."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from crystal import tessellate
from relief import CrystalField
from inclusions import cavity_layers

ROOT = Path(__file__).resolve().parents[1]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def connectivity(tri):
    n = len(tri)
    edges = np.stack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]],axis=1).reshape(-1,2)
    _, inverse, counts = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse,kind='stable')
    first = np.cumsum(counts)-counts
    assert counts.max() <= 2
    outside = order[first[counts==1]]
    ia = order[first[counts==2]]
    ib = order[first[counts==2]+1]
    assert np.array_equal(edges[ia],edges[ib,::-1])
    dual = np.column_stack([ia//3,ib//3]).astype('i4')
    graph = coo_matrix((np.ones(len(dual),bool),dual.T),shape=(n,n))
    components = connected_components(graph,directed=False,return_labels=False)
    return edges[outside], outside//3, edges[ia], dual, int(components)


def surfaces(xy,hi,lo,tri):
    n = len(xy)
    border,owner,shared,dual,components = connectivity(tri)
    a,b = border.T
    # Viewed from outside every triangle is CCW, including narrow prism walls.
    faces = np.vstack([tri,tri[:,::-1]+n,np.column_stack([b,a,a+n]),np.column_stack([b,a+n,b+n])]).astype('i4')
    verts = np.vstack([np.column_stack((xy,hi)),np.column_stack((xy,lo))])
    surface_owner = np.concatenate((np.arange(len(tri)),np.arange(len(tri)),owner,owner)).astype('i4')
    return verts,faces,surface_owner,shared,dual,components


def moments(v, f, density):
    # Integrate signed tetrahedra (0,a,b,c) analytically in SI double precision.
    p = v[f]
    vol = np.einsum('ij,ij->i',p[:,0],np.cross(p[:,1],p[:,2]))/6
    volume = vol.sum()
    s = p.sum(axis=1)
    center = vol @ s/(4*volume)
    m2 = (np.einsum('i,ij,ik->jk',vol,s,s)+np.einsum('i,inj,ink->jk',vol,p,p))/20
    m2 -= volume*np.outer(center,center)
    return volume,center,density*(np.trace(m2)*np.eye(3)-m2)


def write_ply(path, verts, faces):
    header = ('ply\nformat binary_little_endian 1.0\ncomment coordinates in metres\n'
              f'element vertex {len(verts)}\nproperty double x\nproperty double y\nproperty double z\n'
              f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
    records = np.zeros(len(faces),dtype=[('count','u1'),('verts','<i4',(3,))])
    records['count'],records['verts'] = 3,faces
    with path.open('wb') as fp:
        fp.write(header.encode('ascii'))
        verts.astype('<f8').tofile(fp)
        records.tofile(fp)


def generate(cfg, pitch, write=False):
    model = CrystalField(cfg)
    xy,hi,lo,tri = tessellate(model,cfg,pitch)
    verts,faces,owner,shared,dual,components = surfaces(xy,hi,lo,tri)
    void_hi,void_lo,cavity_v,cavity_f,cavity_owner,cavity_id,pores=cavity_layers(xy,hi,lo,tri,model,cfg['seed'])
    surface_id=np.concatenate((np.zeros(len(faces),'i4'),cavity_id))
    faces=np.vstack((faces,cavity_f+len(verts)))
    verts=np.vstack((verts,cavity_v))
    owner=np.concatenate((owner,cavity_owner)).astype('i4')
    p = verts[faces]
    area_vec = .5*np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    areas = np.linalg.norm(area_vec,axis=1)
    normals = area_vec/areas[:,None]
    h = (hi-lo)[tri]
    xy_tri = xy[tri]
    area_xy = area_vec[:len(tri),2]
    gross=area_xy*h.mean(axis=1)
    empty=area_xy*(void_hi-void_lo)[tri].mean(axis=1)
    vols=gross-empty
    # First moments of the ice envelope minus the enclosed air volume.
    solid_height=hi-lo-(void_hi-void_lo)
    net=solid_height[tri]
    totals=net.sum(axis=1)
    cxy=(xy_tri.sum(axis=1)*totals[:,None]+(xy_tri*net[:,:,None]).sum(axis=1))/(4*totals[:,None])
    def square_avg(z):
        return (np.square(z.sum(axis=1)) + np.square(z).sum(axis=1))/12
    zfirst=square_avg(hi[tri])-square_avg(lo[tri])-square_avg(void_hi[tri])+square_avg(void_lo[tri])
    centers=np.column_stack((cxy,zfirst/(2*net.mean(axis=1))))
    internal_area=np.linalg.norm(np.diff(xy[shared],axis=1)[:,0],axis=1)*solid_height[shared].mean(axis=1)
    density = cfg['ice_density_kg_m3']
    vol,com,inertia = moments(verts,faces,density)
    error = abs(vols.sum()/vol-1)
    com_error = np.linalg.norm(vols@centers/vols.sum()-com)
    edges = np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    unique,counts = np.unique(edges,axis=0,return_counts=True)
    outline,_,_,_,_ = connectivity(tri)
    _,outline_degree = np.unique(outline,return_counts=True)
    stable = (components==1 and counts.min()==counts.max()==2 and outline_degree.min()==outline_degree.max()==2
              and area_xy.min()>0 and vols.min()>0 and internal_area.min()>0 and h.min()>0 and error<1e-10 and com_error<1e-13
              and np.linalg.eigvalsh(inertia).min()>0)
    if not stable:
        raise RuntimeError(f'Invalid mesh: components={components}, edge incidence={np.unique(counts)}, '
                           f'outline degree={np.unique(outline_degree)}, relative volume residual={error}')
    projected = area_xy.sum()
    arm = model.primary_lengths()
    mass = vol*density
    temp = cfg['initial_temperature_K']
    cell_mass = density*vols
    enthalpy = cell_mass*cfg['ice_heat_capacity_J_kgK']*(temp-273.15)
    stats = dict(pitch_um=pitch,diameter_mm=float(pdist(xy[ConvexHull(xy).vertices]).max()*1e3),
                 gross_volume_m3=gross.sum(),enclosed_air_volume_m3=empty.sum(),air_pockets=len(pores),
                 internal_interface_area_m2=areas[surface_id>0].sum(),exterior_area_m2=areas[surface_id==0].sum(),
                 minimum_roof_floor_um=float(np.min(np.minimum(hi-void_hi,void_lo-lo)[void_hi>void_lo])*1e6),
                 arm_lengths_mm=arm,primary_axes_deg=np.rad2deg(model.axes).tolist(),outline_loops=len(model.contours),
                 min_column_thickness_um=h.min()*1e6,max_column_thickness_um=h.max()*1e6,
                 mean_column_thickness_um=gross.sum()/projected*1e6,z_extent_um=float(np.ptp(verts[:,2])*1e6),
                 projected_area_m2=projected,surface_area_m2=areas.sum(),volume_m3=vol,mass_kg=mass,
                 center_of_mass_m=com.tolist(),inertia_COM_kg_m2=inertia.tolist(),cells=len(tri),
                 surface_vertices=len(verts),surface_triangles=len(faces),connected_components=components,
                 min_edge_incidence=int(counts.min()),max_edge_incidence=int(counts.max()),
                 outline_max_degree=int(outline_degree.max()),euler_characteristic=len(verts)-len(unique)+len(faces),
                 min_cell_volume_m3=vols.min(),min_triangle_area_m2=areas.min(),
                 mesh_cell_volume_relative_error=error,center_crosscheck_m=com_error,
                 initial_temperature_K=temp,initial_enthalpy_J=enthalpy.sum(),
                 mass_budget_residual_kg=float(cell_mass.sum()-mass),initial_liquid_kg=0.,
                 sensible_to_melting_J=-enthalpy.sum(),full_latent_demand_J=mass*cfg['latent_heat_J_kg'])
    if write:
        for folder in ('geometry','cache','validation'):
            (ROOT/folder).mkdir(exist_ok=True)
        dump(ROOT/'geometry/inclusions.json',pores)
        sy,sx=np.nonzero(model.skeleton)
        np.savez_compressed(ROOT/'geometry/branch_medial_axis.npz',xy_m=(np.column_stack((sx,sy))-model.mid)*model.spacing*1e-3,
                            local_halfwidth_m=model.distance[sy,sx]*1e-3)
        np.savez_compressed(ROOT/'geometry/crystal.npz',vertices_m=verts,triangles=faces,
                            surface_cell=owner,air_pocket_id=surface_id,face_normal=normals,face_area_m2=areas)
        write_ply(ROOT/'geometry/crystal_m.ply',verts,faces)
        np.savez_compressed(ROOT/'cache/cells.npz',xy_m=xy,top_m=hi,bottom_m=lo,tri_xy=tri,
                            center_m=centers,volume_m3=vols,void_volume_m3=empty,void_top_m=void_hi,void_bottom_m=void_lo,projected_area_m2=area_xy,
                            neighbor_pair=dual,shared_vertex_pair=shared,shared_area_m2=internal_area)
        np.savez_compressed(ROOT/'cache/state_0000.npz',t_phys_s=0.,position_m=np.zeros(3),
                            orientation_wxyz=np.array([1.,0.,0.,0.]),ice_mass_kg=cell_mass,
                            liquid_mass_kg=np.zeros_like(cell_mass),enthalpy_J=enthalpy,
                            temperature_K=np.full_like(cell_mass,temp),contact=False,
                            solar_DNI_W_m2=0.,water_vertices_m=np.empty((0,3)),water_triangles=np.empty((0,3),'i4'))
        dump(ROOT/'validation/geometry.json', stats)
        from growth_axes import write_axes
        write_axes()
    return stats


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--convergence',action='store_true')
    args = p.parse_args()
    cfg = json.loads((ROOT/'config/crystal.json').read_text())
    base = generate(cfg,cfg['lattice_pitch_um'],True)
    if args.convergence:
        levels = [generate(cfg,k) for k in (13.,5.5)]
        dump(ROOT/'validation/resolution.json', sorted([base]+levels,key=lambda q:-q['pitch_um']))
    print(json.dumps(base,indent=2))
