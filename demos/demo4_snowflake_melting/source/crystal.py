"""Clip a triangular lattice to the measured branching outline, in SI at export."""
import math
import numpy as np


def tessellate(field_model, cfg, pitch_um):
    """Clip a triangular lattice to the common implicit outline using shared edge IDs."""
    pitch = pitch_um*.001
    r = cfg['mean_radius_mm']*1.16
    ny = math.ceil(2*r/(pitch*math.sqrt(3)/2))+2
    nx = math.ceil(2*r/pitch)+2
    j,i = np.indices((ny,nx))
    xy = np.stack(((i + .5*(j%2))*pitch-r, j*pitch*math.sqrt(3)/2-r),-1).reshape(-1,2)
    nid = np.arange(nx*ny).reshape(ny,nx)
    a,b,c,d = nid[:-1,:-1],nid[:-1,1:],nid[1:,:-1],nid[1:,1:]
    odd = j[:-1,:-1]%2 == 1
    tri = np.concatenate([np.stack([a,b,np.where(odd,d,c)],-1).reshape(-1,3),
                          np.stack([np.where(odd,a,b),d,c],-1).reshape(-1,3)])
    field = field_model.sample(xy,outline_only=True)
    # Snap a nearly coincident contour outward by at most 0.2% of one pitch.
    field[np.abs(field)<.002*pitch] = .002*pitch
    inside = field[tri]>0
    counts = inside.sum(axis=1)
    faces = tri[counts==3].tolist()
    xylist = xy.tolist()
    border = {}
    def crossing(a,b):
        edge = (min(a,b),max(a,b))
        if edge not in border:
            t = field[a]/(field[a]-field[b])
            border[edge] = len(xylist)
            xylist.append((xy[a]+t*(xy[b]-xy[a])).tolist())
        return border[edge]
    for row in tri[(counts>0)&(counts<3)]:
        poly = []
        for a,b in zip(row,np.roll(row,-1)):
            if field[a]>0:
                poly.append(a)
            if (field[a]>0) != (field[b]>0):
                poly.append(crossing(a,b))
        for j in range(1,len(poly)-1):
            faces.append([poly[0],poly[j],poly[j+1]])
    used, inv = np.unique(faces,return_inverse=True)
    planar = np.asarray(xylist)[used]
    hi,lo = field_model.sample(planar)
    return planar*1e-3, hi*1e-3, lo*1e-3, inv.reshape(-1,3).astype('i4')
