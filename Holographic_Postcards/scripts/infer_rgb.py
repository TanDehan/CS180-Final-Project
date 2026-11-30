#!/usr/bin/env python3
"""Build a single-image photo scene with predicted disparity from Depth Anything V2.
Requires internet on FIRST execution to fetch pretrained weights; install optional deps.
This code uses the image only, not Middlebury oracle disparity.
"""
from pathlib import Path
import argparse, shutil
import cv2
import numpy as np


def infer(image_path,output,model='depth-anything/Depth-Anything-V2-Small-hf',
          max_disparity_px=55,min_disparity_px=2,device=-1):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit('Install optional dependencies: pip install transformers torch') from exc
    path=Path(image_path)
    image=cv2.imread(str(path))
    if image is None:raise FileNotFoundError(path)
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    from PIL import Image
    pipe=pipeline('depth-estimation',model=model,device=device)
    result=pipe(Image.fromarray(rgb))
    raw=result.get('predicted_depth',result.get('depth'))
    if hasattr(raw,'detach'): raw=raw.detach().cpu().numpy()
    raw=np.asarray(raw,dtype=np.float32).squeeze()
    if raw.shape!=rgb.shape[:2]:raw=cv2.resize(raw,(rgb.shape[1],rgb.shape[0]),cv2.INTER_LINEAR)
    if not np.isfinite(raw).any(): raise ValueError('Depth model produced no finite samples')
    low,high=np.percentile(raw[np.isfinite(raw)],[2,98])
    norm=np.clip((raw-low)/max(high-low,1e-6),0,1)
    # Depth Anything V2's relative output is larger for nearer regions.
    d=min_disparity_px+norm*(max_disparity_px-min_disparity_px)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(output/'im0.png'),image)
    np.save(output/'disp0.npy',d.astype(np.float32))
    (output/'DEPTH_SOURCE.txt').write_text(
      f'RGB-only Depth Anything model: {model}\n'
      f'Normalized with image-specific 2nd and 98th percentiles to range '
      f'{min_disparity_px}-{max_disparity_px} px at native width. '
      'No camera calibration or metric depth is implied.\n')
    print('Created RGB-only scene:',output)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--output',default='data/photos/my_postcard')
    ap.add_argument('--model',default='depth-anything/Depth-Anything-V2-Small-hf')
    ap.add_argument('--max-disparity-px',type=float,default=55.)
    ap.add_argument('--min-disparity-px',type=float,default=2.)
    ap.add_argument('--device',type=int,default=-1)
    a=ap.parse_args()
    infer(a.image,a.output,a.model,a.max_disparity_px,a.min_disparity_px,a.device)
