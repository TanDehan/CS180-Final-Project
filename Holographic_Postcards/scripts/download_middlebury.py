#!/usr/bin/env python3
"""Fetch public Middlebury 2014 stereo TRAINING scenes from official site.
Do not redistribute downloaded image assets without checking their terms.
"""
import argparse
from pathlib import Path
import requests

BASE='https://vision.middlebury.edu/stereo/data/scenes2014/datasets'
TRAINING={'Adirondack','Jadeplant','Motorcycle','Piano','Pipes','Playroom','Playtable','Recycle','Shelves','Vintage'}

def download(names,output,timeout=90):
    for name in names:
        if name not in TRAINING:
            raise ValueError(f'Unknown or unsupported training scene: {name}; choose {sorted(TRAINING)}')
        folder=Path(output)/(name+'-perfect');folder.mkdir(parents=True,exist_ok=True)
        for filename in ('im0.png','im1.png','disp0.pfm','calib.txt'):
            dest=folder/filename
            if dest.exists() and dest.stat().st_size>200:
                print('Already present:',dest); continue
            url=f'{BASE}/{name}-perfect/{filename}'
            print('Downloading',url,flush=True)
            try:
                with requests.get(url,stream=True,timeout=timeout) as r:
                    r.raise_for_status()
                    with (folder/(filename+'.part')).open('wb') as f:
                        for block in r.iter_content(256*1024):
                            if block:f.write(block)
                (folder/(filename+'.part')).rename(dest)
            except Exception:
                (folder/(filename+'.part')).unlink(missing_ok=True)
                raise
        print('Ready:',folder)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scenes',nargs='+',default=['Adirondack','Jadeplant','Recycle'])
    ap.add_argument('--output',default='data/middlebury')
    args=ap.parse_args()
    download(args.scenes,args.output)
