#!/usr/bin/env python3
"""Export gallery sequence to MP4 using imageio-ffmpeg."""
import argparse,json
from pathlib import Path
import imageio.v2 as imageio

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--site',default='site')
    ap.add_argument('--scene',default=None)
    ap.add_argument('--method',choices=['optimized','fixed'],default='optimized')
    ap.add_argument('--out',default='outputs/holographic_postcard.mp4')
    ap.add_argument('--fps',type=int,default=12)
    a=ap.parse_args()
    site=Path(a.site)
    scenes=json.loads((site/'gallery.json').read_text())['scenes']
    sc=next((x for x in scenes if x['id']==a.scene),None) if a.scene else scenes[0]
    if sc is None:raise SystemExit('Scene not found. Options: '+', '.join(x['id'] for x in scenes))
    target=Path(a.out);target.parent.mkdir(parents=True,exist_ok=True)
    with imageio.get_writer(str(target),fps=a.fps,codec='libx264',quality=8,macro_block_size=2) as wr:
        for p in sc['sequences'][a.method]:
            wr.append_data(imageio.imread(site/p))
    print('Saved',target)

if __name__=='__main__':main()
