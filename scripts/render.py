#!/usr/bin/env python3
"""Render calibrated fixed crops directly from originals. Requires ffmpeg with drawtext.
Crop format w:h:x:y; placement format x:y in the panel body. Scale is isotropic via width.
Positive lag trims teacher; negative trims Me. All dimensions should be even.
"""
import argparse, subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('me'); p.add_argument('teacher'); p.add_argument('--lag',type=float,required=True); p.add_argument('--duration',type=float,required=True); p.add_argument('--start',type=float,default=0)
for name in ('me','teacher'):
 p.add_argument('--'+name+'-crop',required=True); p.add_argument('--'+name+'-width',type=int,required=True); p.add_argument('--'+name+'-xy',default='(ow-iw)/2:(oh-ih)/2')
p.add_argument('--crf', type=int, default=18, help='H.264 quality (default: 18)')
p.add_argument('--preset', default='fast', help='libx264 encoding preset (default: fast)')
p.add_argument('--panel-width',type=int,default=720); p.add_argument('--body-height',type=int,default=1080); p.add_argument('--band',type=int,default=64); p.add_argument('--fps',type=int,default=30); p.add_argument('--audio',choices=['me','teacher'],default='me'); p.add_argument('--output',default='dance_comparison'); a=p.parse_args()
for speed,suffix in [(1,''),(.75,'_slow')]:
 filters=[]
 for i,name,label in [(0,'me','Me'),(1,'teacher','Teacher')]:
  crop=getattr(a,name+'_crop'); width=getattr(a,name+'_width'); xy=getattr(a,name+'_xy')
  filters.append(f'[{i}:v]trim=duration={a.duration},setpts=(PTS-STARTPTS)/{speed},crop={crop},scale={width}:-2,setsar=1,pad={a.panel_width}:{a.body_height}:{xy}:black,pad=iw:ih+{a.band}:0:{a.band}:black,drawtext=text={label}:fontcolor=white:fontsize=32:x=(w-tw)/2:y=({a.band}-th)/2,fps={a.fps}[v{i}]')
 filters.append('[v0][v1]hstack=inputs=2[v]'); ai=0 if a.audio=='me' else 1
 filters.append(f'[{ai}:a]atrim=duration={a.duration},asetpts=PTS-STARTPTS,atempo={speed}[a]')
 out=Path(a.output+suffix+'.mp4'); out.parent.mkdir(parents=True,exist_ok=True)
 subprocess.run(['ffmpeg','-hide_banner','-y','-ss',str(a.start+max(0,-a.lag)),'-i',a.me,'-ss',str(a.start+max(0,a.lag)),'-i',a.teacher,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-c:v','libx264','-crf',str(a.crf),'-preset',a.preset,'-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart','-shortest',str(out)],check=True)
