import argparse
from pathlib import Path
from .core import process_video

p=argparse.ArgumentParser(description='Create Motion Story photographs from video')
p.add_argument('video',type=Path)
p.add_argument('--output',type=Path,default=Path('outputs/cli'))
p.add_argument('--moments',type=int,default=5)
p.add_argument('--style',choices=['clean','balanced','dynamic'],default='balanced')
p.add_argument('--threshold',type=float,default=25)
a=p.parse_args()
r=process_video(a.video,a.output,a.moments,a.style,a.threshold)
for k,v in r['methods'].items():
 print(k,'file:',a.output/v['image'],'timestamps:',[x['t'] for x in v['moments']],v['metrics'])
for warning in r['warnings']:print('Warning:',warning)
