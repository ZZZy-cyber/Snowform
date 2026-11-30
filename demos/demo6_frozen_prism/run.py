"""Reproducible local entry points. Run with the Python interpreter of the Demo 6 environment."""
import argparse,json,os,subprocess,sys,shutil
from pathlib import Path
SRC=Path(__file__).resolve().parent
from configuration import ROOT,OUT
BLENDER=shutil.which('blender') or '/Applications/Blender.app/Contents/MacOS/Blender'
def py(script,*args):subprocess.run([sys.executable,str(SRC/script),*map(str,args)],check=True)
def blend(file,script,*args):
    cmd=[BLENDER,'-b']+([str(file)] if file else [])+['--python-exit-code','1','-P',str(SRC/script)]
    if args:cmd+=['--',*map(str,args)]
    subprocess.run(cmd,check=True)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('studio');sub.add_parser('bench')
    f=sub.add_parser('fluid');f.add_argument('run');f.add_argument('--cells',type=int,required=True);f.add_argument('--end',type=float,default=5);f.add_argument('--control',choices=['drop','float','still'],default='drop')
    g=sub.add_parser('mesh');g.add_argument('run');g.add_argument('--cells',type=int,required=True);g.add_argument('--first',type=int,default=0);g.add_argument('--last',type=int,default=180)
    h=sub.add_parser('melt');h.add_argument('run');h.add_argument('thermal');h.add_argument('--dx',type=float,default=.00075)
    s=sub.add_parser('light');s.add_argument('run');s.add_argument('--packets',type=int,default=524288);s.add_argument('--step',type=int,choices=[5,10],default=10);s.add_argument('--side',type=int,default=80)
    t=sub.add_parser('timeline');t.add_argument('run');t.add_argument('thermal')
    sub.add_parser('clay');sub.add_parser('editable')
    r=sub.add_parser('render');r.add_argument('out');r.add_argument('--frames',default='1-450');r.add_argument('--scale',type=int,required=True);r.add_argument('--samples',type=int,required=True);r.add_argument('--exr',action='store_true')
    e=sub.add_parser('encode');e.add_argument('frames');e.add_argument('movie')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.action=='studio':
        blend(None,'scene.py');blend(OUT/'Frozen_Prism.blend','export_optical.py')
    elif a.action=='bench':py('validation.py')
    elif a.action=='fluid':
        binary=OUT/'mac_solver'
        candidates = [os.environ.get('EIGEN3_INCLUDE_DIR'), '/usr/include/eigen3',
                      '/opt/homebrew/include/eigen3', '/usr/local/include/eigen3']
        eigen = next((Path(p) for p in candidates if p and (Path(p)/'Eigen/Dense').is_file()), None)
        if eigen is None:
            raise RuntimeError('Set EIGEN3_INCLUDE_DIR to the directory containing Eigen/Dense')
        subprocess.run([os.environ.get('CXX', 'c++'),'-std=c++17','-O3','-DNDEBUG','-I'+str(eigen),str(SRC/'mac.cpp'),'-o',str(binary)],check=True)
        model=json.loads((OUT/'specimen.json').read_text())
        from configuration import CHIPPED
        env=os.environ.copy()
        if CHIPPED:
            env['PRISM_RIGID_MODEL']=str(OUT/'rigid_model.txt')
            from scipy.spatial import ConvexHull
            import numpy as np
            path=OUT/'collision_support.txt';support=np.loadtxt(path)
            np.savetxt(path,support[ConvexHull(support).vertices])
        from meniscus import release_z
        subprocess.run(list(map(str,[binary,a.cells,model['mass_kg'],release_z(model),a.end,OUT/a.run,a.control])),env=env,check=True)
    elif a.action=='mesh':py('geometry.py','--run',a.run,'--n',a.cells,'--first',a.first,'--last',a.last)
    elif a.action=='melt':
        pose=OUT/a.run/'geometry/180.npz';py('thermal.py','--dx',a.dx,'--run',a.thermal,'--pose',pose)
        py('thermal_frames.py',OUT/a.thermal,pose)
    elif a.action=='light':
        files=sorted((OUT/a.run/'geometry').glob('*.npz'))
        if not files:raise FileNotFoundError('missing geometry cache for '+a.run)
        py('dynamic_light.py',*files,'--packets',a.packets,'--step',a.step,'--side',a.side)
    elif a.action=='timeline':py('timeline.py',a.run,a.thermal)
    elif a.action=='clay':py('clay.py')
    elif a.action=='editable':blend(OUT/'Frozen_Prism.blend','editable.py',OUT/'timeline.csv')
    elif a.action=='render':blend(OUT/'Frozen_Prism.blend','render_sequence.py','--out',OUT/a.out,'--frames',a.frames,'--scale',a.scale,'--samples',a.samples,*(['--exr'] if a.exr else []))
    elif a.action=='encode':py('encode.py',OUT/a.frames,OUT/a.movie)
if __name__=='__main__':main()
