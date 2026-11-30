"""Encode only complete, contiguous input sequences. Verify decoded frame count."""
import argparse,subprocess,json
from pathlib import Path
import imageio_ffmpeg as ff
def encode(frames,out):
    files=[frames/f'{i:04}.png' for i in range(1,451)]
    missing=[str(p) for p in files if not p.is_file()]
    if missing: raise FileNotFoundError(missing[:3])
    exe=ff.get_ffmpeg_exe()
    subprocess.run([exe,'-v','error','-y','-framerate','30','-start_number','1','-i',str(frames/'%04d.png'),
                    '-frames:v','450','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    count,duration=ff.count_frames_and_secs(str(out))
    if count!=450 or abs(duration-15)>.04:raise RuntimeError((count,duration))
    print(out,count,duration)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('out',type=Path);a=p.parse_args();encode(a.frames,a.out)
