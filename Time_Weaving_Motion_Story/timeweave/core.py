"""CPU-first time-composite photography.

All sampled frames are registered in one fixed-camera coordinate system.
Background = temporal median. Single foreground = largest significant moving blob.
An optional externally supplied mask sequence can replace background subtraction.
Two modes: uniform temporal sampling and overlap/diversity-aware selection.
No pretrained model or GPU required.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math
from typing import Any

import cv2
import numpy as np

@dataclass
class Moment:
    frame_index: int
    time: float
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: int
    quality: float
    mask: np.ndarray


def load_frames(path: str | Path, max_width: int=640, max_frames: int=120,
                max_seconds: float=25) -> tuple[list[np.ndarray], list[float], dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Could not decode this video. Try MP4 (H.264) or MOV encoded with a supported codec.')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1 or fps > 240:
        fps = 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n/fps if n > 0 else 0
    if duration > max_seconds * 1.75:
        cap.release()
        raise ValueError(f'Please trim the video to about {max_seconds} seconds or less (received {duration:.1f}s).')
    step = max(1, int(math.ceil(min(n if n>0 else max_frames*2, fps*max_seconds) / max_frames)))
    frames, times = [], []
    idx = 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        if idx/fps > max_seconds: break
        if idx % step == 0:
            h,w = frame.shape[:2]
            if w > max_width:
                scale = max_width/w
                frame=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
            frames.append(frame)
            times.append(idx/fps)
            if len(frames) >= max_frames: break
        idx += 1
    cap.release()
    if len(frames) < 8:
        raise ValueError('Video too short or unreadable. Provide at least 8 decodable frames.')
    return frames, times, {'fps':fps,'original_frame_count':n,'sampled_frames':len(frames),
        'duration':round(times[-1],3),'size':[int(frames[0].shape[1]),int(frames[0].shape[0])]}


def background_median(frames: list[np.ndarray]) -> np.ndarray:
    # 120 x 360 x 640 x 3 uint8 ~= 83 MB, acceptable on commodity laptops
    stack=np.stack(frames[::max(1,len(frames)//60)],axis=0)
    return np.median(stack,axis=0).astype(np.uint8)


def extract_mask(frame: np.ndarray, background: np.ndarray,
                 threshold: float=25.0) -> np.ndarray:
    """Extract one dominant moving connected component; intended for static-camera clips."""
    diff=cv2.absdiff(frame,background)
    # Hue-insensitive per-pixel BGR separation; emphasize multiple changed channels.
    change=np.max(diff,axis=2).astype(np.uint8)
    change=cv2.GaussianBlur(change,(5,5),0)
    mask=np.where(change >= threshold,255,0).astype(np.uint8)
    h,w=mask.shape
    k=max(3,(min(h,w)//95)|1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
    if n <= 1: return np.zeros((h,w),dtype=np.uint8)
    min_area=max(50,int(h*w*0.001))
    max_area=int(h*w*0.40)
    indices=[i for i in range(1,n) if min_area <= int(stats[i,cv2.CC_STAT_AREA]) <= max_area]
    if not indices: return np.zeros((h,w),dtype=np.uint8)
    i=max(indices,key=lambda i:int(stats[i,cv2.CC_STAT_AREA]))
    selected=np.where(labels==i,255,0).astype(np.uint8)
    # Fill holes inside the silhouette but preserve outside boundaries.
    contours,_=cv2.findContours(selected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(selected,contours,-1,255,thickness=cv2.FILLED)
    return selected


def _moments_from_masks(frames:list[np.ndarray],times:list[float],masks:list[np.ndarray]) -> list[Moment]:
    H,W=frames[0].shape[:2]
    areas=[int(np.count_nonzero(m)) for m in masks]
    ref_area=np.median([a for a in areas if a>0]) if any(a>0 for a in areas) else 1
    out=[]
    for i,(fr,t,mask,area) in enumerate(zip(frames,times,masks,areas)):
        if area < H*W*0.001 or area > H*W*0.4: continue
        ys,xs=np.where(mask>0)
        if not len(xs): continue
        x0,x1=int(xs.min()),int(xs.max())+1
        y0,y1=int(ys.min()),int(ys.max())+1
        # Low area change, strong edges and limited clipping yield higher quality.
        patch=cv2.cvtColor(fr[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
        sharp=min(1.,float(cv2.Laplacian(patch,cv2.CV_32F).var())/350.) if patch.size else 0
        stable=float(np.exp(-abs(math.log(max(area,1)/max(ref_area,1)))))
        touches=int(x0<=1)+int(y0<=1)+int(x1>=W-1)+int(y1>=H-1)
        quality=0.4*sharp+0.6*stable-0.16*touches
        out.append(Moment(i,float(t),(float(xs.mean()/W),float(ys.mean()/H)),(x0,y0,x1,y1),area,float(quality),mask))
    return out


def analyze_frames(frames:list[np.ndarray],times:list[float],threshold:float=25,
                   supplied_masks:list[np.ndarray]|None=None) -> tuple[np.ndarray,list[Moment],list[str]]:
    bg=background_median(frames)
    warnings=[]
    if supplied_masks is not None:
        if len(supplied_masks)!=len(frames):
            raise ValueError('Provided masks must match number of frames')
        masks=[cv2.resize(m, (frames[0].shape[1],frames[0].shape[0]),interpolation=cv2.INTER_NEAREST)
               if m.shape[:2]!=frames[0].shape[:2] else m for m in supplied_masks]
        masks=[np.where(m>0,255,0).astype(np.uint8) for m in masks]
    else:
        masks=[extract_mask(f,bg,threshold) for f in frames]
    moments=_moments_from_masks(frames,times,masks)
    if len(moments)<2:
        raise ValueError('Not enough moving-subject frames. Use a static camera, clear moving foreground and uncluttered background, or a DAVIS video with masks.')
    frac=len(moments)/len(frames)
    if frac<0.45:
        warnings.append('Foreground extraction was unreliable in many frames. Try a steadier video with a distinct moving subject.')
    if supplied_masks is None:
        # A moving median background creates many changed pixels even in empty scene regions.
        changed=np.mean([np.count_nonzero(m)/m.size for m in masks])
        if changed>0.15:
            warnings.append('Large foreground area detected; a moving camera or busy background may reduce accuracy.')
    return bg,moments,warnings


def _mask_iou(a:np.ndarray,b:np.ndarray) -> float:
    # ROI shortcut to avoid expensive full-image mask comparisons.
    aa=(a>0);bb=(b>0)
    inter=np.count_nonzero(aa&bb)
    union=np.count_nonzero(aa|bb)
    return float(inter/union) if union else 0.


def _weights(style:str) -> dict:
    presets={
     'clean':{'overlap':5.0,'diversity':1.1,'span':0.6,'quality':0.3,'temporal':0.8},
     'balanced':{'overlap':3.2,'diversity':1.8,'span':1.0,'quality':0.45,'temporal':0.8},
     'dynamic':{'overlap':1.65,'diversity':2.8,'span':0.8,'quality':0.65,'temporal':0.4},
    }
    return presets.get(style,presets['balanced'])


def select_moments(moments:list[Moment],count:int=5,style:str='balanced',
                   method:str='optimized') -> list[Moment]:
    """Select candidate timestamps; deterministic greedy initialization + local swaps."""
    if not moments: return []
    count=max(1,min(int(count),len(moments),10))
    if method=='uniform':
        idxs=np.linspace(0,len(moments)-1,count)
        ids=[]
        for x in idxs:
            i=int(round(x))
            if i not in ids: ids.append(i)
        return [moments[i] for i in ids]
    # Candidate pool max 64 retains feasible optimization on laptop.
    if len(moments)>64:
        ids=np.unique(np.linspace(0,len(moments)-1,64).round().astype(int))
        pool=[moments[int(i)] for i in ids]
    else: pool=moments
    n=len(pool);count=min(count,n)
    overlaps=np.eye(n,dtype=np.float64)
    small_masks=[cv2.resize(m.mask,(128,72),interpolation=cv2.INTER_NEAREST) for m in pool]
    distances=np.zeros((n,n),dtype=np.float64)
    times=np.array([m.time for m in pool])
    qualities=np.array([m.quality for m in pool])
    for i in range(n):
        for j in range(i+1,n):
            overlaps[i,j]=overlaps[j,i]=_mask_iou(small_masks[i],small_masks[j])
            distances[i,j]=distances[j,i]=float(np.linalg.norm(np.subtract(pool[i].center,pool[j].center)))
    t_span=max(float(times.max()-times.min()),1e-6)
    weights=_weights(style)
    q_scale=max(float(qualities.max()-qualities.min()),1e-6)
    qualities=(qualities-qualities.min())/q_scale
    def score(indices:list[int]) -> float:
        if not indices:return -1e9
        s=sorted(indices)
        val=weights['quality']*float(qualities[s].mean())
        if len(s)>1:
            ii,jj=np.triu_indices(len(s),k=1)
            ov=overlaps[np.ix_(s,s)][ii,jj]
            ds=distances[np.ix_(s,s)][ii,jj]
            val+=weights['diversity']*float(np.minimum(ds/0.48,1).mean())
            val-=weights['overlap']*float(ov.mean())
            val+=weights['span']*float((times[s].max()-times[s].min())/t_span)
            dt=np.diff(np.sort(times[s]))
            val+=weights['temporal']*float(min(1,dt.min()/max(t_span/max(count-1,1),1e-6)))
        return val
    # Start from best quality among chronologically early frames to encourage story coverage.
    selected=[int(np.argmax(qualities + 0.08*(1-(times-times.min())/t_span)))]
    while len(selected)<count:
        nxt=max((i for i in range(n) if i not in selected), key=lambda i:score(selected+[i]))
        selected.append(nxt)
    for _ in range(3):
        improved=False
        for pos in range(count):
            old=selected[pos]; best=old; value=score(selected)
            for candidate in range(n):
                if candidate in selected:continue
                trial=selected.copy();trial[pos]=candidate
                test=score(trial)
                if test>value+1e-9:
                    best=candidate;value=test
            if best!=old:selected[pos]=best;improved=True
        if not improved:break
    return sorted([pool[i] for i in selected],key=lambda m:m.time)


def opacity_schedule(selected:list[Moment], oldest_opacity:float=0.35, newest_opacity:float=1.0) -> list[float]:
    """Assign lower opacity to older moments and higher opacity to newer ones."""
    if not selected:
        return []
    if len(selected) == 1:
        return [float(newest_opacity)]
    oldest_opacity=float(np.clip(oldest_opacity,0.0,1.0))
    newest_opacity=float(np.clip(newest_opacity,oldest_opacity,1.0))
    return [float(oldest_opacity + (newest_opacity-oldest_opacity)*i/(len(selected)-1))
            for i in range(len(selected))]


def render_composite(frames:list[np.ndarray],background:np.ndarray,
                     selected:list[Moment], oldest_opacity:float=0.35,
                     newest_opacity:float=1.0) -> tuple[np.ndarray,np.ndarray,dict]:
    """Composite selected silhouettes on static background and paint click-ID map.

    Older selected moments are rendered more transparently, while newer moments
    appear more opaque. This helps communicate temporal order in the final image.
    """
    result=background.astype(np.float32).copy()
    clickmap=np.zeros(background.shape,dtype=np.uint8)
    H,W=background.shape[:2]
    occupancy=np.zeros((H,W),dtype=np.uint8)
    ratios=[]
    opacities=opacity_schedule(selected, oldest_opacity, newest_opacity)
    for index,(m,opacity) in enumerate(zip(selected, opacities),1):
        mask=(m.mask>0).astype(np.uint8)*255
        overlap=float(np.count_nonzero((occupancy>0)&(mask>0))/max(np.count_nonzero(mask),1))
        ratios.append(overlap)
        occupancy=np.maximum(occupancy,mask)
        # feather 1.2px to remove harsh cutout jaggies, then scale by time-based opacity
        alpha=(cv2.GaussianBlur(mask.astype(np.float32)/255.,(5,5),0.9)*opacity)[:,:,None]
        source=frames[m.frame_index].astype(np.float32)
        result=alpha*source+(1-alpha)*result
        clickmap[mask>0,2]=index
    return np.clip(result,0,255).astype(np.uint8),clickmap,{
        'mean_subject_overlap':round(float(np.mean(ratios)),4) if ratios else 0.,
        'max_subject_overlap':round(float(max(ratios)),4) if ratios else 0.,
        'selected_fraction_covered':round(float(np.count_nonzero(occupancy))/float(H*W),4),
        'time_span_seconds':round(float(selected[-1].time-selected[0].time),3) if selected else 0.,
        'mean_pose_center_distance':round(float(np.mean([
            np.linalg.norm(np.subtract(a.center,b.center)) for i,a in enumerate(selected) for b in selected[i+1:]])),4)
            if len(selected)>1 else 0.,
        'oldest_opacity':round(float(opacities[0]),3) if opacities else 0.,
        'newest_opacity':round(float(opacities[-1]),3) if opacities else 0.,
    }


def write_result(out_dir:str|Path, frames:list[np.ndarray],bg:np.ndarray,moments:list[Moment],
                 count:int,style:str, info:dict, warnings:list[str]|None=None)->dict:
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(out/'background.jpg'),bg,[cv2.IMWRITE_JPEG_QUALITY,90])
    result={'info':info, 'style':style, 'requested_moments':count,
            'warnings':warnings or [],'methods':{}}
    for method in ['uniform','optimized']:
        selected=select_moments(moments,count,style,method)
        picture,clickmap,metrics=render_composite(frames,bg,selected)
        cv2.imwrite(str(out/f'{method}.png'),picture)
        cv2.imwrite(str(out/f'{method}_map.png'),clickmap)
        entries=[]
        for idx,m in enumerate(selected):
            thumb=frames[m.frame_index].copy()
            x0,y0,x1,y1=m.bbox
            cv2.rectangle(thumb,(x0,y0),(x1,y1),(108,239,193),2)
            if thumb.shape[1]>260:
                thumb=cv2.resize(thumb,(260,round(thumb.shape[0]*260/thumb.shape[1])),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out/f'{method}_thumb_{idx}.jpg'),thumb,[cv2.IMWRITE_JPEG_QUALITY,85])
            opacities=opacity_schedule(selected)
            entries.append({'id':idx+1,'t':round(m.time,3),'frame_index':m.frame_index,
                            'bbox':m.bbox,'center':m.center,'area':m.area,
                            'quality':round(m.quality,3),'opacity':round(opacities[idx],3),
                            'thumbnail':f'{method}_thumb_{idx}.jpg'})
        result['methods'][method]={'image':f'{method}.png','clickmap':f'{method}_map.png',
                                  'metrics':metrics,'moments':entries}
    if result['methods']['optimized']['metrics']['mean_subject_overlap'] > result['methods']['uniform']['metrics']['mean_subject_overlap']:
        result['warnings'].append('The selected aesthetic objective did not reduce overlap on this clip. Compare the two modes visually; optimization is not guaranteed to outperform every baseline.')
    (out/'result.json').write_text(json.dumps(result,indent=2))
    return result


def process_video(video:str|Path,out_dir:str|Path,count:int=5,style:str='balanced',threshold:float=25.)->dict:
    frames,times,info=load_frames(video)
    bg,moments,warnings=analyze_frames(frames,times,threshold)
    info['candidate_frames']=len(moments)
    return write_result(out_dir,frames,bg,moments,count,style,info,warnings)
