"""Blender materials for a metre-scaled, UV-mapped surface using Poly Haven Snow 02."""
from pathlib import Path

SOURCE='https://polyhaven.com/a/snow_02'


def _snow_images(pack):
    import bpy
    folder=Path(__file__).resolve().parent/'assets'/'snow_02'
    maps={}
    for kind in ('diff','rough','bump'):
        image=bpy.data.images.load(str(folder/f'snow_02_{kind}_2k.jpg'),check_existing=True)
        image.colorspace_settings.name='sRGB' if kind=='diff' else 'Non-Color'
        if pack and image.packed_file is None:image.pack()
        maps[kind]=image
    return maps


def make_snow_materials(base):
    maps=_snow_images(pack=True)
    materials=[]
    for name,bump_strength,grain_relief in [('雪板表面',.36,.00012),('新鲜断面',.61,.00022),('松散细雪',.48,.00016)]:
        mat=base.copy();mat.name=name+' · Snow 02'
        mat['source']=SOURCE;mat['tile_width_m']=2.;mat['license']='CC0';mat.asset_mark()
        mat.asset_data.author='Snowform / Rob Tuytel (Snow 02)'
        mat.asset_data.description='米制干雪。使用活动 UV，1 个 UV 单位覆盖 2 米。'
        mat.asset_data.tags.new('Snow')
        nodes=mat.node_tree.nodes;link=mat.node_tree.links.new
        shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
        out=next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
        for n in list(nodes):
            if n!=shader and n!=out:nodes.remove(n)
        shader.location=(520,140);out.location=(830,140)
        shader.inputs['IOR'].default_value=1.31
        shader.inputs['Specular IOR Level'].default_value=.34
        shader.inputs['Subsurface Weight'].default_value=.04
        shader.inputs['Subsurface Scale'].default_value=.05
        shader.inputs['Subsurface Radius'].default_value=(.035,.045,.06)
        def node(t,x,y,label):
            n=nodes.new(t);n.location=(x,y);n.label=label
            return n
        coords=node('ShaderNodeTexCoord',-1050,200,'每个 UV 周期对应两米')
        textures={}
        for k,y in [('diff',530),('rough',180),('bump',-160)]:
            tex=node('ShaderNodeTexImage',-800,y,{'diff':'雪面颜色','rough':'实物粗糙度','bump':'雪面细凹凸'}[k])
            tex.image=maps[k];tex.interpolation='Linear'
            link(coords.outputs['UV'],tex.inputs['Vector'])
            textures[k]=tex.outputs['Color']
        # Preserve photographed spatial contrast while matching the clean dry-snow albedo.
        albedo=node('ShaderNodeMapRange',-430,530,'干雪反射率')
        for k,val in [('From Min',.22),('From Max',.59),('To Min',.61),('To Max',.97)]:
            albedo.inputs[k].default_value=val
        link(textures['diff'],albedo.inputs['Value']);link(albedo.outputs[0],shader.inputs['Base Color'])
        link(textures['rough'],shader.inputs['Roughness'])
        micro=node('ShaderNodeTexNoise',-790,-530,'亚毫米冰粒')
        micro.noise_dimensions='2D';micro.inputs['Scale'].default_value=4100
        micro.inputs['Detail'].default_value=1.2
        link(coords.outputs['UV'],micro.inputs['Vector'])
        grain=node('ShaderNodeBump',-380,-540,'细粒法线')
        grain.inputs['Distance'].default_value=grain_relief;grain.inputs['Strength'].default_value=.24
        link(micro.outputs['Fac'],grain.inputs['Height'])
        bump=node('ShaderNodeBump',-75,-180,'雪面起伏')
        bump.inputs['Distance'].default_value=.0024;bump.inputs['Strength'].default_value=bump_strength
        link(textures['bump'],bump.inputs['Height']);link(grain.outputs[0],bump.inputs['Normal'])
        link(bump.outputs[0],shader.inputs['Normal'])
        materials.append(mat)
    return materials


def series_cube_rest(vertices_m, rest_m, faces):
    """Filter the 42-cell reconstruction's nearest-sample offsets, never the surface."""
    import numpy as np
    # A free-fall translation is constant and survives the average exactly.
    # Smoothing rest positions directly would round the material coordinates at edges.
    shift = np.asarray(rest_m, dtype=float) - vertices_m
    a, b, c = faces.T
    degree = np.bincount(faces.ravel(), minlength=len(shift))
    for _ in range(3):
        centers = (shift[a] + shift[b] + shift[c]) / 3
        values = np.column_stack([
            sum(np.bincount(ix, weights=centers[:, j], minlength=len(shift)) for ix in (a,b,c))
            for j in range(3)
        ])
        connected = degree > 0
        shift[connected] = values[connected] / degree[connected, None]
    return (vertices_m + shift).astype('f')


def bind_surface_state(mesh, surface, verify=False):
    """Attach SI scalar point attributes and explicit availability for shader use."""
    import numpy as np
    names=('density_kg_m3','J','collapse','damage','opening_m')
    present='surface_schema' in surface
    if present and int(surface['surface_schema'])!=1:raise ValueError('Unknown surface state schema')
    mask=surface['field_valid'] if present else np.zeros(5,dtype='B')
    count=len(mesh.vertices)
    def put(name,values,integer=False):
        data=np.ascontiguousarray(values,dtype='i' if integer else 'f')
        if data.shape!=(count,) or not np.isfinite(data).all():raise ValueError('Invalid mesh attribute '+name)
        attr=mesh.attributes.new(name,'INT' if integer else 'FLOAT','POINT')
        attr.data.foreach_set('value',data)
        if verify:
            back=np.empty_like(data);attr.data.foreach_get('value',back)
            if not np.array_equal(back,data):raise ValueError('Attribute roundtrip: '+name)
    for j,(name,neutral) in enumerate(zip(names,(0.,1.,0.,0.,0.))):
        put('snow_'+name,surface[name] if present else np.full(count,neutral))
        put('snow_has_'+name,np.full(count,mask[j]))
    if present:
        ids=surface['source_ids'];w=surface['source_weights']
        put('snow_source_id',ids[np.arange(count),np.argmax(w,axis=1)],True)
        mesh['snow_time_s']=float(surface['time_s']);mesh['snow_source_frame']=int(surface['source_frame'])
        mesh['snow_source_kind']=int(surface['source_kind'])
    else:
        put('snow_source_id',np.full(count,-1),True)
        mesh['snow_source_kind']=0
    return int(np.dot(mask.astype(int),2**np.arange(len(mask))))


def configure_series_snow(material, kind, scene_units_per_m):
    """Build the series look; call the result with metres per pixel when framing changes."""
    nodes = material.node_tree.nodes
    connect = material.node_tree.links.new
    shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    output = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')
    for n in list(nodes):
        if n not in (shader, output):
            nodes.remove(n)
    shader.location = (550, 100)
    output.location = (850, 100)

    def node(typename, label, x, y):
        n = nodes.new(typename)
        n.label = label
        n.location = (x, y)
        return n

    def ranged(socket, label, interval, values, x, y):
        n = node('ShaderNodeMapRange', label, x, y)
        for key, value in zip(('From Min','From Max','To Min','To Max'), (*interval,*values)):
            n.inputs[key].default_value = value
        connect(socket, n.inputs['Value'])
        return n.outputs['Result']

    shader.inputs['IOR'].default_value = 1.31
    shader.inputs['Specular IOR Level'].default_value = .5
    shader.inputs['Subsurface Weight'].default_value = .08
    shader.inputs['Subsurface Radius'].default_value = (.7, .88, 1.)
    shader.inputs['Subsurface Scale'].default_value = .00038 * scene_units_per_m
    coords = node('ShaderNodeAttribute', '材料坐标 · 米', -1150, 180)
    coords.attribute_name = 'reference_m'
    ref = coords.outputs['Vector']
    cube = kind == 'snow_cube'
    filters = []
    normal = None

    if not cube:
        images = _snow_images(pack=False)
        tile = node('ShaderNodeVectorMath', 'Snow 02 · 两米实物区域', -940, 540)
        tile.operation = 'SCALE'
        tile.inputs['Scale'].default_value = .5
        connect(ref, tile.inputs[0])
        channels = {}
        for key, y in [('diff',760),('rough',510),('bump',260)]:
            tex = node('ShaderNodeTexImage', images[key].name, -720, y)
            tex.image = images[key]
            tex.projection = 'BOX'
            tex.projection_blend = .35
            connect(tile.outputs[0], tex.inputs['Vector'])
            channels[key] = tex.outputs['Color']
        # The scan has a narrow roughness distribution. Remap the measured contrast
        # to a useful dry-snow lobe and protect against dark scan outliers in albedo.
        albedo = ranged(channels['diff'], '洁净干雪反射率', (.24,.44), (.65,.94), -340, 760)
        roughness = ranged(channels['rough'], '实拍粗糙度变化', (.78,.84), (.63,.87), -340, 510)
        broad = node('ShaderNodeBump', '摄影雪面凹凸', -340, 240)
        broad.inputs['Distance'].default_value = .006 * scene_units_per_m
        broad.inputs['Strength'].default_value = .62
        connect(channels['bump'], broad.inputs['Height'])
        normal = broad.outputs['Normal']
        connect(albedo, shader.inputs['Base Color'])
        connect(roughness, shader.inputs['Roughness'])
        material['source'] = SOURCE
        material['license'] = 'CC0'
        material['tile_width_m'] = 2.
    else:
        shader.inputs['Base Color'].default_value = (.88,.91,.93,1.)

    # Give the close-up granular variation without drawing nodule silhouettes.
    # At the landscape scale the middle band represents millimetre surface relief.
    bands = [(.00028 if cube else .0036, .000030 if cube else .00036, .69),
             (.000073, .000010, .60)]
    for i, (wavelength, depth, strength) in enumerate(bands):
        y = -110 - 290*i
        noise = node('ShaderNodeTexNoise', f'雪面起伏 · {wavelength*1000:.3g} mm', -720, y)
        noise.inputs['Scale'].default_value = 1./wavelength
        noise.inputs['Detail'].default_value = 1.5
        noise.inputs['Roughness'].default_value = .57
        connect(ref, noise.inputs['Vector'])
        bump = node('ShaderNodeBump', '像素足迹过滤的法线', -90 + 200*i, y)
        bump.inputs['Distance'].default_value = depth * scene_units_per_m
        connect(noise.outputs['Fac'], bump.inputs['Height'])
        if normal is not None:
            connect(normal, bump.inputs['Normal'])
        normal = bump.outputs['Normal']
        filters.append((bump.inputs['Strength'], wavelength, strength))
        if cube and i == 0:
            # The scanner resolves ~1 mm per texel: a tile crop on this 3.2 mm
            # specimen has no meaningful microstructure. Use the grain-scale field.
            r = ranged(noise.outputs['Fac'], '粒面粗糙度', (.25,.73), (.86,.51), -340, 610)
            connect(r, shader.inputs['Roughness'])
            a = ranged(noise.outputs['Fac'], '孔隙散射的明暗变化', (.22,.76), (.79,.94), -340, 820)
            connect(a, shader.inputs['Base Color'])
    connect(normal, shader.inputs['Normal'])

    def update_pixel_size(m_per_pixel):
        if m_per_pixel <= 0:
            raise ValueError('Projected pixel size must be positive')
        for socket, wavelength, strength in filters:
            # Fade unresolved bands over a continuous interval around two pixels.
            t = min(1., max(0., (wavelength/m_per_pixel - 1.) / 2.))
            socket.default_value = strength * t*t*(3.-2.*t)
    return update_pixel_size
