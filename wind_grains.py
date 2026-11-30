"""Display samples of airborne mass parcels as individually oriented, faceted ice fragments."""
import json
from pathlib import Path
import numpy as np


def uniform(key, salt):
    """Stable independent draws across frames, keyed by parcel and representative index."""
    x = key.astype(np.uint32) ^ np.uint32(salt)
    x ^= x >> 16
    x *= np.uint32(0x7feb352d)
    x ^= x >> 15
    x *= np.uint32(0x846ca68b)
    x ^= x >> 16
    return (x.astype(float) + .5) / 2**32


def _representatives(q, options):
    """Keep the same marker number on every surviving parcel through time."""
    ids, mass = q['id'], q['mass']
    diam = q['diameter'].astype(float)
    physical_count = mass / (np.pi / 6 * q['loading'] * diam**3)
    scale = np.where(diam < .00015, options['fine_display_scale'], options['coarse_display_scale'])
    # Allocate by projected area up to the parcel's display budget. Never feed the
    # missed area back into fog or combine it into an arbitrarily large white bead.
    equivalents = np.minimum(physical_count / scale**2, options['max_samples_per_parcel'])
    count = np.floor(equivalents + uniform(ids, 8749)).astype(int)
    index = np.repeat(np.arange(len(ids)), count)
    marker = np.arange(len(index)) - np.repeat(np.cumsum(count)-count, count)
    key = (ids[index] * 97 + marker).astype(np.uint32)
    return index, key, diam[index]*scale[index]


def sample_frame(q, surface, dx, origin, options):
    from scipy.ndimage import map_coordinates
    index, key, display_diameter = _representatives(q, options)
    draw = lambda salt: uniform(key, salt)
    centers = q['xyz'][index].astype(float)
    at = lambda xy: map_coordinates(surface, ((xy-origin)/dx).T,order=1,mode='nearest',prefilter=False)
    clearance = np.maximum(0., centers[:,2] - at(centers[:,:2]))
    # The packet is initially confined to the source patch and broadens in flight.
    age=q['age'][index]
    spread=.0015 + np.minimum(age,.24)*.064
    # A triangular footprint avoids the bright outlines of identically sized packet boxes.
    centers[:,0] += (draw(191)+draw(5851)-1)*spread*1.8
    centers[:,1] += (draw(881)+draw(9209)-1)*spread
    centers[:,2] = at(centers[:,:2]) + clearance + (draw(941)+draw(1301)-1)*np.minimum(clearance*.50,spread*.8)
    size = display_diameter * (.85+.30*draw(445))
    v = q['velocity'][index]
    speed = np.linalg.norm(v, axis=1)
    # Ice fragments tumble. Keep a short exposure on the wide view and freeze
    # the native-diameter close-up, where individual facets are resolvable.
    dims = np.column_stack((size + np.minimum(speed*options['shutter_s'],.28*size),
                            size*(.59+.43*draw(389)), size*(.19+.33*draw(137))))
    spin=(2*draw(7103)-1)*38
    rot = np.column_stack((2*np.pi*draw(1831)+spin*age,
                           -np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])) + .65*np.sin(6.28*draw(797)+age*spin),
                           np.arctan2(v[:,1],v[:,0])+(2*draw(2357)-1)*1.25+age*spin*.36))
    return dict(xyz=centers.astype('f'),size=dims.astype('f'),rot=rot.astype('f'),
                chip=(draw(667)*4).astype('i'),parent=q['id'][index],air_kg=q['mass'].sum())


def _chip_collection(ice):
    """Unit-scale, faceted reprojections of the existing four display shapes."""
    import bpy
    chips=bpy.data.collections.new('飞雪 · 碎晶形态')
    outlines=[
        [(-.48,-.19),(-.21,-.43),(.26,-.38),(.49,.08),(.17,.44),(-.38,.30)],
        [(-.5,-.12),(-.13,-.47),(.4,-.22),(.5,.2),(.13,.38),(-.30,.32)],
        [(-.49,-.27),(-.22,-.18),(-.19,-.39),(.04,-.25),(.50,-.12),(.32,.32),(.05,.15),(-.26,.42),(-.48,.15)],
        [(-.43,-.32),(-.05,-.46),(.46,-.1),(.23,.33),(-.16,.42),(-.5,.08)]]
    for j,poly in enumerate(outlines):
        n=len(poly)
        verts=[(x,y,-.32) for x,y in poly]+[(.76*x+.03,.76*y,.19+.09*((k+j)%3)) for k,(x,y) in enumerate(poly)]+[(.09,-.05,.5)]
        faces=[tuple(range(n-1,-1,-1))]+[(k,(k+1)%n,n+(k+1)%n,n+k) for k in range(n)]+[(n+k,n+(k+1)%n,2*n) for k in range(n)]
        mesh=bpy.data.meshes.new(f'Chip {j}');mesh.from_pydata(verts,[],faces);mesh.materials.append(ice)
        chips.objects.link(bpy.data.objects.new(mesh.name,mesh))
    return chips


def _write_points(mesh, xyz, size, rot, chip):
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set('co',np.ascontiguousarray(xyz,'f').ravel())
    for name,values,typ,channel,dtype in [('size',size,'FLOAT_VECTOR','vector','f'),
                                          ('rot',rot,'FLOAT_VECTOR','vector','f'),
                                          ('chip',chip,'INT','value','i')]:
        field='snow_'+name
        attr=mesh.attributes.get(field)
        if attr is None:
            attr=mesh.attributes.new(field,typ,'POINT')
        attr.data.foreach_set(channel,np.ascontiguousarray(values,dtype).ravel())
    mesh.update()


def _instance_node(group,points,collection,idx,x):
    node,link=group.nodes.new,group.links.new
    info=node('GeometryNodeCollectionInfo');info.location=(x,-80)
    info.inputs['Collection'].default_value=collection;info.inputs['Separate Children'].default_value=True
    inst=node('GeometryNodeInstanceOnPoints');inst.location=(x+200,160)
    inst.inputs['Pick Instance'].default_value=True
    link(points,inst.inputs['Points']);link(info.outputs[0],inst.inputs['Instance']);link(idx,inst.inputs['Instance Index'])
    return inst


def _instance_chips(group,points,chips):
    node,link=group.nodes.new,group.links.new
    def field(name,typ,y):
        attr=node('GeometryNodeInputNamedAttribute');attr.location=(0,y)
        attr.data_type=typ;attr.inputs['Name'].default_value='snow_'+name
        return attr.outputs['Attribute']
    particles=_instance_node(group,points,chips,field('chip','INT',-350),200)
    link(field('size','FLOAT_VECTOR',-540),particles.inputs['Scale'])
    link(field('rot','FLOAT_VECTOR',-730),particles.inputs['Rotation'])
    out=node('NodeGroupOutput');out.location=(650,160);link(particles.outputs[0],out.inputs[0])


class SeriesWindChips:
    """One mesh of sample points, instancing four shared templates. Call update(surface, time_s) per frame."""
    def __init__(self,folder,ice):
        import bpy
        self.folder=Path(folder)
        self.times=None
        self.mesh=bpy.data.meshes.new('Transported grain samples')
        self.obj=bpy.data.objects.new('Airborne snow',self.mesh)
        bpy.context.scene.collection.objects.link(self.obj)
        group=bpy.data.node_groups.new('Transported ice fragments','GeometryNodeTree')
        for io in ('INPUT','OUTPUT'):
            group.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
        origin=group.nodes.new('NodeGroupInput')
        _instance_chips(group,origin.outputs['Geometry'],_chip_collection(ice))
        self.obj.modifiers.new('Display individual facets','NODES').node_group=group

    def update(self,surface,time_s):
        xyz=surface['grain_xyz']
        if 'grain_chip' in surface:
            chip=surface['grain_chip']
        elif len(xyz):
            # Old baked surfaces omitted the shape index. Recover the original draw
            # from this exact transport state, keyed by parcel ID and marker number.
            if self.times is None:
                with np.load(self.folder/'wind.npz') as run:
                    self.times=run['time']
                    self.options=json.loads(str(run['config']))['display']
            i=int(np.searchsorted(self.times,time_s))
            if i>=len(self.times) or self.times[i]!=time_s:
                raise ValueError(f'No archived wind cloud at {time_s} s')
            with np.load(self.folder/f'cloud_{i:04d}.npz') as cloud:
                _,key,_=_representatives(cloud,self.options)
            chip=(uniform(key,667)*4).astype('i')
        else:
            chip=np.empty(0,'i')
        if len(chip)!=len(xyz):
            raise ValueError('Number of grain shapes differs from the baked sample count')
        self.mesh.clear_geometry()
        _write_points(self.mesh,xyz,surface['grain_size'],surface['grain_rot'],chip)


def add_grains(folder, count):
    import bpy
    frames = bpy.data.collections.new('飞雪轨迹 · 各帧')
    for i in range(count):
        name=f'Flight {i:04d}'
        with np.load(Path(folder)/f'grains_{i:04d}.npz') as q:
            mesh=bpy.data.meshes.new(name)
            _write_points(mesh,q['xyz'],q['size'],q['rot'],q['chip'])
        frames.objects.link(bpy.data.objects.new(name,mesh))
    ice=bpy.data.materials.new('飞雪 · 不规则碎晶')
    ice.use_nodes=True
    bs=next(n for n in ice.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=(.87,.94,.99,1)
    bs.inputs['Roughness'].default_value=.32
    bs.inputs['IOR'].default_value=1.31
    chips=_chip_collection(ice)
    seed=bpy.data.meshes.new('飞雪采样原点');seed.from_pydata([(0,0,0)],[],[])
    obj=bpy.data.objects.new('飞雪 · 随轨迹运动的离散碎晶',seed);bpy.context.scene.collection.objects.link(obj)
    group=bpy.data.node_groups.new('读取帧与碎晶形态','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):
        group.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    node,link=group.nodes.new,group.links.new
    clock=node('GeometryNodeInputSceneTime');clock.location=(-950,-280)
    sub=node('ShaderNodeMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=1;sub.location=(-740,-280)
    link(clock.outputs['Frame'],sub.inputs[0])
    origin=node('NodeGroupInput');origin.location=(-710,220)
    frame=_instance_node(group,origin.outputs[0],frames,sub.outputs[0],-650)
    real=node('GeometryNodeRealizeInstances');real.location=(-220,210);link(frame.outputs[0],real.inputs[0])
    _instance_chips(group,real.outputs[0],chips)
    obj.modifiers.new('按缓存显示飞雪','NODES').node_group=group
    return obj
