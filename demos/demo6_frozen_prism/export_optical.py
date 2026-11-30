"""Export evaluated Blender interfaces once, including bevels and explicit cavity meshes."""
from pathlib import Path
import bpy,numpy as np
out=Path(bpy.data.filepath).parent
vertices=[];faces=[];inside=[];outside=[];offset=0
for obj in bpy.context.scene.objects:
    if obj.type!='MESH': continue
    interfaces={'Tank':(1,0),'Free surface':(2,0),'Ice':(3,0),'Enclosed air':(4,3),'Honed limestone':(5,0)}
    kind=next((k for k in interfaces if obj.name.startswith(k)),None)
    if not kind:continue
    v=bpy.context.view_layer.depsgraph
    evaluated=obj.evaluated_get(v);mesh=evaluated.to_mesh();mesh.calc_loop_triangles()
    pts=np.empty(len(mesh.vertices)*3,'f');mesh.vertices.foreach_get('co',pts)
    transform=np.array(evaluated.matrix_world)
    pts=pts.reshape(-1,3)@transform[:3,:3].T+transform[:3,3]
    tri=np.empty(len(mesh.loop_triangles)*3,'i');mesh.loop_triangles.foreach_get('vertices',tri)
    tri=tri.reshape(-1,3);a,b=interfaces[kind]
    mi=np.full(len(tri),a,'i1');mo=np.full(len(tri),b,'i1')
    if kind=='Tank':
        mat=np.array([t.material_index for t in mesh.loop_triangles])
        mo[mat==1]=2
        # Glass base touching the Lambertian receiver is one shared interface.
        mo[np.max(abs(pts[tri,2]),axis=1)<1e-7]=5
    if kind=='Honed limestone':
        # Region below the tank shares z=0. Trace it implicitly at the dielectric exit.
        pass
    faces.append(tri+offset);offset+=len(pts);vertices.append(pts)
    inside.append(mi);outside.append(mo);evaluated.to_mesh_clear()
np.savez_compressed(out/'interfaces.npz',v=np.vstack(vertices).astype('f4'),f=np.vstack(faces),
                    inside=np.concatenate(inside),outside=np.concatenate(outside))
