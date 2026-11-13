"""DAVIS 2017 adapter + fixed versus optimized, using provided pixel-level masks.

Download DAVIS 2017 yourself from https://davischallenge.org/davis2017/code.html
Dataset directory should contain JPEGImages/480p/SEQUENCE/ and
Annotations/480p/SEQUENCE/ as in official packages. Supports one indexed object
from a sequence (object ID 1 by default) for Mode A. This script does not train.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json
import sys
import numpy as np
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from timeweave.core import analyze_frames, background_median, extract_mask, write_result


def load_davis_sequence(root:Path,sequence:str,object_id:int=1,
                        limit:int=120,max_width:int=640,fps:float=24):
    image_dir=root/'JPEGImages'/'480p'/sequence
    mask_dir=root/'Annotations'/'480p'/sequence
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f'DAVIS sequence missing: {image_dir} or {mask_dir}')
    paths=sorted(image_dir.glob('*.jpg'))
    matched=[(im,mask_dir/(im.stem+'.png')) for im in paths if (mask_dir/(im.stem+'.png')).exists()]
    if len(matched)<8: raise ValueError('Need at least 8 matched images and masks for the sequence')
    idxs=np.unique(np.linspace(0,len(matched)-1,min(limit,len(matched))).round().astype(int))
    frames,masks,times=[],[],[]
    for idx in idxs:
        im_path,mask_path=matched[int(idx)]
        frame=cv2.imread(str(im_path))
        raw=np.array(Image.open(mask_path)) # preserves palette indices
        h,w=frame.shape[:2]
        if w>max_width:
            new_size=(max_width,round(h*max_width/w))
            frame=cv2.resize(frame,new_size,interpolation=cv2.INTER_AREA)
            raw=cv2.resize(raw.astype(np.uint8),new_size,interpolation=cv2.INTER_NEAREST)
        masks.append((raw==object_id).astype(np.uint8)*255)
        frames.append(frame)
        times.append(float(idx/fps))
    return frames,masks,times


def evaluate_mask_iou(frames,masks,threshold=25):
    bg=background_median(frames)
    scores=[]
    for frame,truth in zip(frames,masks):
        pred=extract_mask(frame,bg,threshold)>0
        truth=truth>0
        intersection=np.logical_and(pred,truth).sum()
        union=np.logical_or(pred,truth).sum()
        scores.append(float(intersection/union) if union else 1.)
    return {'mean_mask_iou':round(float(np.mean(scores)),4),
            'median_mask_iou':round(float(np.median(scores)),4),
            'n_frames':len(scores)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--davis-root',type=Path,required=True)
    parser.add_argument('--sequence',required=True)
    parser.add_argument('--object-id',type=int,default=1)
    parser.add_argument('--moments',type=int,default=5)
    parser.add_argument('--style',choices=['clean','balanced','dynamic'],default='balanced')
    parser.add_argument('--threshold',type=float,default=25.)
    parser.add_argument('--fps',type=float,default=24.)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs'/'davis')
    a=parser.parse_args()
    frames,masks,times=load_davis_sequence(a.davis_root,a.sequence,a.object_id,fps=a.fps)
    bg,moments,warnings=analyze_frames(frames,times,supplied_masks=masks)
    info={'dataset':'DAVIS 2017','sequence':a.sequence,'object_id':a.object_id,
          'sampled_frames':len(frames),'candidate_frames':len(moments),
          'duration':round(times[-1]-times[0],3),
          'size':[frames[0].shape[1],frames[0].shape[0]],
          'mask_source':'provided DAVIS object annotations'}
    a.output.mkdir(parents=True,exist_ok=True)
    r=write_result(a.output,frames,bg,moments,a.moments,a.style,info,warnings)
    scores=evaluate_mask_iou(frames,masks,a.threshold)
    (a.output/'davis_mask_evaluation.json').write_text(json.dumps(scores,indent=2))
    print('DAVIS RESULTS:')
    print('  automatic extraction vs provided mask:',scores)
    for name,payload in r['methods'].items():
        print(' ',name,payload['metrics'],'frames:',[m['frame_index'] for m in payload['moments']])
    print('Wrote results to:',a.output)

if __name__=='__main__':main()
