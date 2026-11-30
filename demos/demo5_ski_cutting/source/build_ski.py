"""Build the preview ski, alpine binding and empty boot in metric ski coordinates."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scene import STATIONS, half_width, rocker, thickness

ASSETS = ROOT / "assets"
PALETTE = {
    "base": (.073, .098, .12), "steel": (.67, .73, .74),
    "sidewall": (.82, .56, .24), "deck": (.055, .175, .19),
    "glacier": (.17, .42, .41), "bone": (.87, .88, .77),
    "copper": (.95, .37, .103), "graphite": (.115, .138, .15),
    "rubber": (.048, .064, .074), "shell": (.74, .235, .09),
    "collar": (.84, .31, .12), "liner": (.155, .185, .20),
}
vertices, faces = [], []


def patch(material, points, polygons):
    first = len(vertices) + 1
    vertices.extend(points)
    for poly in polygons:
        for i in range(1, len(poly) - 1):
            faces.append((material, (first + poly[0], first + poly[i], first + poly[i + 1])))


def loft(material, sections, caps=True):
    n = len(sections[0])
    polys = [(i*n+j, i*n+(j+1)%n, (i+1)*n+(j+1)%n, (i+1)*n+j)
             for i in range(len(sections)-1) for j in range(n)]
    if caps:
        polys += [tuple(range(n-1, -1, -1)), tuple((len(sections)-1)*n+j for j in range(n))]
    patch(material, [p for ring in sections for p in ring], polys)


def oval(z, cx, rx, ry, exponent=.78, count=36):
    def shape(v):
        return math.copysign(abs(v)**exponent, v)
    return [(cx+rx*shape(math.cos(2*math.pi*i/count)), ry*shape(math.sin(2*math.pi*i/count)), z)
            for i in range(count)]


def horizontal_loft(mat, levels, exponent=.72):
    loft(mat, [oval(*level, exponent=exponent) for level in levels])


def tube(mat, path, radius, count=8):
    rings = []
    for i, p in enumerate(path):
        before, after = path[max(0,i-1)], path[min(len(path)-1,i+1)]
        d = [b-a for a,b in zip(before, after)]
        length = math.sqrt(sum(x*x for x in d))
        d = [x/length for x in d]
        ref = [0,0,1] if abs(d[2]) < .8 else [1,0,0]
        u = [d[1]*ref[2]-d[2]*ref[1], d[2]*ref[0]-d[0]*ref[2], d[0]*ref[1]-d[1]*ref[0]]
        length = math.sqrt(sum(x*x for x in u))
        u = [x/length for x in u]
        v = [d[1]*u[2]-d[2]*u[1], d[2]*u[0]-d[0]*u[2], d[0]*u[1]-d[1]*u[0]]
        rings.append([tuple(a+radius*(b*math.cos(2*math.pi*j/count)+c*math.sin(2*math.pi*j/count))
                            for a,b,c in zip(p,u,v)) for j in range(count)])
    loft(mat, rings)


def ski(profile):
    # Two rails surround a running base, sandwich sidewall and crowned topsheet.
    sections = []
    for x,w,b,t in profile:
        sections.append([(x,-w,b+.0018),(x,-w+.0012*w/.06,b),(x,w-.0012*w/.06,b),
                         (x,w,b+.0018),(x,w*.994,b+.0032),(x,w*.94,b+t),
                         (x,0,b+t+.0007),(x,-w*.94,b+t),(x,-w*.994,b+.0032)])
    mats = ["steel","base","steel","steel","sidewall","deck","deck","sidewall","steel"]
    for i in range(len(sections)-1):
        a,b=sections[i:i+2]
        for j,mat in enumerate(mats):
            k=(j+1)%len(mats)
            patch(mat,[a[j],a[k],b[k],b[j]],[(0,1,2,3)])
    for ring in (sections[0], list(reversed(sections[-1]))):
        patch("steel",ring,[tuple(range(len(ring)))])
    # Printed colour fields follow rocker and local sidecut including the taper.
    def ribbon(mat, xlo, xhi, bounds):
        strip=[r for r in profile if xlo <= r[0] <= xhi]
        def edge(r):
            x,w,b,t=r
            left,right=bounds((x-xlo)/(xhi-xlo))
            return [(x,q*w,b+t+.0007*(1-abs(q))+.00019) for q in (left,right)]
        for a,b in zip(strip, strip[1:]):
            a1,a2=edge(a)
            b1,b2=edge(b)
            patch(mat,[a1,b1,b2,a2],[(0,1,2,3)])
    ribbon("glacier",.19,.835,lambda s:(-.91+.68*s,-.05+.84*s))
    ribbon("bone",.33,.82,lambda s:(-.85+.68*s,-.77+.74*s))
    ribbon("copper",.56,.84,lambda s:(-.15+.74*s,.02+.70*s))
    ribbon("glacier",-.84,-.19,lambda s:(-.78+.78*s,-.1+1.01*s))
    ribbon("bone",-.77,-.35,lambda s:(-.55+.54*s,-.46+.54*s))
    ribbon("copper",-.77,-.54,lambda s:(.03+.15*s,.28+.2*s))


def binding():
    # Different toe and heel jaws, a lifted heel lever, and paired spring pivots.
    for cx,rx in [(.14,.073),(-.156,.072)]:
        horizontal_loft("graphite",[(.014,cx,rx*.93,.046),(.021,cx,rx,.05),(.028,cx,rx*.94,.047)],.55)
    horizontal_loft("steel",[(.024,.159,.044,.039),(.03,.159,.045,.04)],.53)
    horizontal_loft("graphite",[(.027,.183,.04,.04),(.041,.181,.039,.048),(.062,.19,.026,.036),(.066,.187,.019,.026)])
    horizontal_loft("graphite",[(.023,-.177,.041,.04),(.039,-.171,.046,.046),(.071,-.169,.034,.044),(.080,-.174,.024,.036)])
    horizontal_loft("copper",[(.072,-.183,.035,.024),(.085,-.193,.033,.02),(.091,-.2,.024,.018)])
    for sign in [-1,1]:
        tube("steel",[(.162,sign*.038,.039),(.151,sign*.053,.052),(.126,sign*.053,.05)],.005)
        tube("steel",[(-.166,sign*.035,.047),(-.148,sign*.047,.059),(-.132,sign*.047,.057)],.005)


def boot():
    horizontal_loft("rubber",[(.03,0,.151,.047),(.036,.001,.157,.051),(.047,0,.155,.052),(.051,-.004,.147,.05)],.57)
    # The toe box recedes into the forward-leaning ankle shell.
    horizontal_loft("shell",[(.047,-.002,.143,.049),(.059,-.002,.148,.054),
                             (.08,-.004,.144,.056),(.092,-.017,.123,.056),
                             (.115,-.036,.093,.053),(.144,-.047,.07,.051),
                             (.171,-.048,.065,.053),(.19,-.043,.065,.055)])
    horizontal_loft("collar",[(.144,-.046,.071,.055),(.159,-.045,.073,.059),
                              (.19,-.038,.071,.060),(.22,-.028,.071,.06),
                              (.248,-.021,.067,.059),(.256,-.02,.063,.056)])
    horizontal_loft("liner",[(.252,-.020,.060,.054),(.269,-.016,.06,.054),(.281,-.015,.055,.050)])
    # Recessed opening in the padded liner, visible from high angles.
    outer=oval(.281,-.015,.055,.050)
    inner=oval(.282,-.014,.039,.035)
    loft("liner",[outer,inner],False)
    loft("rubber",[inner,oval(.269,-.014,.032,.029)],True)
    for z,cx,rx,ry in [(.168,-.043,.074,.061),(.216,-.031,.073,.061)]:
        horizontal_loft("graphite",[(z,cx,rx,ry),(z+.011,cx+.003,rx,ry)])
        tube("steel",[(cx+.053,-.045,z+.006),(cx+.034,-.060,z+.009),(cx+.006,-.062,z+.009)],.0035)
    for cx,top,span in [(.084,.098,.032),(.038,.123,.039)]:
        tube("graphite",[(cx+.01,-.051,top-.022),(cx,-span,top),(cx-.014,0,top+.008),
                         (cx-.014,span,top),(cx, .052,top-.02)],.006)
        tube("steel",[(cx+.008,-.049,top-.014),(cx-.002,-.039,top+.002),(cx-.012,-.017,top+.007)],.003)
    for side in [-1,1]:
        tube("steel",[(-.054,side*.053,.145),(-.054,side*.06,.145)],.009,16)


def write():
    x = np.unique(np.r_[STATIONS, np.linspace(STATIONS[0], STATIONS[-1], 161)])
    profile = np.stack([x, half_width(x), rocker(x), thickness(x)], axis=1)
    ski(profile)
    binding()
    boot()
    with (ASSETS/"ski.mtl").open("w") as f:
        for name,rgb in PALETTE.items():
            f.write("newmtl %s\nKd %.4f %.4f %.4f\nKs .14 .14 .14\nNs 55\n\n" % (name,*rgb))
    with (ASSETS/"ski.obj").open("w") as f:
        f.write("# metric local ski, +X nose, +Y left, +Z up\nmtllib ski.mtl\no Ski_and_binding\n")
        for p in vertices:
            f.write("v %.7f %.7f %.7f\n" % p)
        last=None
        for mat,tri in faces:
            if mat!=last:
                f.write("usemtl "+mat+"\n")
                last=mat
            f.write("f %d %d %d\n" % tri)
    print(f"{len(vertices)} vertices, {len(faces)} triangles")


if __name__ == "__main__":
    write()
