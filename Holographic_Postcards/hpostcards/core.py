"""Core single-image scene reprojection and artifact-aware path optimization.

Middlebury convention: image0 -> image1 uses x1 = x0 - disparity0.
The input is one RGB view and its disparity estimate (GT for oracle experiment,
learned for RGB-only mode). This is a 2.5D approximation, not a recovered 3D scene.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
import cv2
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def decorator(f): return f
        return decorator


def read_pfm(path: str | Path) -> np.ndarray:
    """Load PFM disparity; negative/infinite depths are preserved for later filtering."""
    with open(path, 'rb') as f:
        ident = f.readline().rstrip()
        if ident not in [b'Pf', b'PF']:
            raise ValueError('Not a PFM file')
        color = ident == b'PF'
        line = f.readline().decode().strip()
        while line.startswith('#'):
            line = f.readline().decode().strip()
        w, h = map(int, line.split())
        scale = float(f.readline().decode().strip())
        byte_order = '<' if scale < 0 else '>'
        arr = np.fromfile(f, dtype=byte_order+'f4')
    expected = w*h*(3 if color else 1)
    if arr.size != expected:
        raise ValueError(f'Incorrect PFM size, expected {expected}, got {arr.size}')
    return np.flipud(arr.reshape((h,w,3) if color else (h,w))).astype(np.float32)


def load_image(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None: raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.uint8(np.clip(img,0,255)), cv2.COLOR_RGB2BGR))


def scale_scene(rgb: np.ndarray, disparity: np.ndarray, max_width: int = 700,
                target: np.ndarray | None = None):
    """Resize calibrated disparities in *pixels*, scaled with image width."""
    h,w = rgb.shape[:2]
    factor = min(1., max_width/w)
    if factor >= 1:
        return rgb, disparity.astype(np.float32), target
    nw = int(round(w*factor)); nh = int(round(h*factor))
    rgb = cv2.resize(rgb, (nw,nh), interpolation=cv2.INTER_AREA)
    valid = np.isfinite(disparity) & (disparity>0)
    vals = np.where(valid, disparity, 0.).astype('float32')
    num = cv2.resize(vals, (nw,nh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid.astype('float32'),(nw,nh),interpolation=cv2.INTER_AREA)
    d = np.where(den>0.5,num/np.maximum(den,1e-6)*factor, np.nan).astype('float32')
    if target is not None:
        target = cv2.resize(target, (nw,nh), interpolation=cv2.INTER_AREA)
    return rgb,d,target


def repair_disparity(disp: np.ndarray) -> np.ndarray:
    disp = np.asarray(disp, np.float32)
    valid = np.isfinite(disp)&(disp>0)
    if not np.any(valid):
        raise ValueError('Disparity must include finite, positive values')
    lo,hi = np.percentile(disp[valid], [1,99.5])
    x = np.clip(np.where(valid,disp,lo),max(lo,0.01),max(hi,lo+0.01)).astype(np.float32)
    missing = (~valid).astype('uint8')
    if missing.any():
        # Fill invalid samples, but preserve sharp *valid* depth boundaries.
        x = cv2.inpaint(x, missing, 3, cv2.INPAINT_TELEA)
    return x.astype(np.float32)


@njit(cache=True)
def _splat(rgb, d, pose):
    h,w = d.shape
    z = np.full((h,w), -1e12, dtype=np.float32)
    # First pass: select nearest depth at each destination pixel (z-buffer).
    for y in range(h):
        for x in range(w):
            u = x-pose*d[y,x]
            l = int(np.floor(u))
            for j in range(2):
                xx = l+j
                if 0 <= xx < w and ((j==0 and u-l<0.9999) or (j==1 and u-l>0.0001)) and d[y,x]>z[y,xx]: z[y,xx] = d[y,x]
    acc = np.zeros((h,w,3), np.float32)
    weight = np.zeros((h,w), np.float32)
    for y in range(h):
        for x in range(w):
            val = d[y,x]
            u = x-pose*val
            l = int(np.floor(u)); a = u-l
            for j in range(2):
                xx=l+j
                if 0<=xx<w and val>=z[y,xx]-0.8:
                    wt = (1-a) if j==0 else a
                    if wt>0:
                        for c in range(3): acc[y,xx,c]+=wt*rgb[y,x,c]
                        weight[y,xx]+=wt
    return acc,weight


def render(rgb: np.ndarray, d: np.ndarray, pose: float,
           fill: bool = True) -> tuple[np.ndarray,np.ndarray]:
    """Forward splat with visibility testing, optionally Telea-fill disocclusions.
    Returns (rendered RGB, RAW missing pixel mask before inpainting).
    """
    acc, wt = _splat(np.ascontiguousarray(rgb.astype(np.float32)),
                     np.ascontiguousarray(d.astype(np.float32)),float(pose))
    valid=wt>1e-4
    out=np.where(valid[...,None],acc/np.maximum(wt[...,None],1e-6),0).clip(0,255).astype('uint8')
    holes=(~valid).astype('uint8')
    if fill and np.any(holes):
        out=cv2.inpaint(out, holes, 4, cv2.INPAINT_TELEA)
    return out,holes


@dataclass
class PoseStats:
    pose: float
    parallax_px: float
    hole_fraction: float
    edge_hole_fraction: float
    score: float
    feasible: bool


def pose_stats(d: np.ndarray, pose: float, hole_budget: float=0.04,
               edge_budget: float=0.21) -> PoseStats:
    """Pose quality proxies (no reference image needed). Whole image includes borders."""
    h,w=d.shape
    # Image-free occupancy is adequate for camera selection.
    y,x=np.indices((h,w))
    mapped=np.rint(x-pose*d).astype(np.int32)
    good=(mapped>=0)&(mapped<w)
    occupied=np.zeros(h*w, dtype=np.uint8)
    occupied[(y[good]*w+mapped[good]).ravel()]=1
    coverage=occupied.reshape(h,w)
    # Ignore 1px sampling gaps; report coherent disocclusions.
    hole=(1-coverage).astype(np.uint8)
    hole=cv2.morphologyEx(hole,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    hole_frac=float(hole.mean())
    grad=np.abs(cv2.Sobel(d,cv2.CV_32F,1,0,ksize=3))/8.
    thresh=max(1.0,float(np.percentile(grad,95)))
    boundaries=(grad>thresh).astype('uint8')
    boundaries=cv2.dilate(boundaries,np.ones((5,5),np.uint8),iterations=1)
    edge_holes=float(np.sum(hole*boundaries)/max(1,int(boundaries.sum())))
    parallax=float(abs(pose)*(np.percentile(d,90)-np.percentile(d,10)))
    # A perceivable disparity spread gives better parallax than a global 2D shift.
    parallax_norm=min(parallax / max(w*.075,1.),1.)
    score=2.0*parallax_norm-3.0*hole_frac-1.3*edge_holes
    feasible=hole_frac<=hole_budget and edge_holes<=edge_budget
    return PoseStats(float(pose),parallax,hole_frac,edge_holes,float(score),bool(feasible))


def optimize_amplitude(d: np.ndarray, max_pose:float=1.0,
                       hole_budget:float=0.04, edge_budget:float=0.21,
                       grid_count:int=21) -> tuple[PoseStats, list[PoseStats]]:
    """Select largest *feasible* camera excursion; among comparable amplitudes prefer quality.

    Starts at zero and uses one horizontal direction for Middlebury's calibrated
    left-to-right stereo axis. The camera trajectory goes out and back.
    """
    candidates=[pose_stats(d,float(p),hole_budget,edge_budget)
                for p in np.linspace(0,max_pose,grid_count)]
    feasible=[q for q in candidates if q.feasible]
    if feasible:
        best=max(feasible,key=lambda q: (q.parallax_px, q.score))
    else:
        best=min(candidates,key=lambda q:q.hole_fraction+q.edge_hole_fraction)
    return best,candidates


def trajectory(amplitude:float,frames:int=31) -> np.ndarray:
    # Smooth out-and-back with zero end velocity; loopable with 1 duplicated endpoint.
    if frames<3: raise ValueError('Need >= 3 frames')
    t=np.linspace(0,2*np.pi,frames)
    return (float(amplitude)*.5*(1-np.cos(t))).astype('float32')


def evaluate_reference(rendered:np.ndarray,target:np.ndarray,missing:np.ndarray|None=None):
    if target.shape!=rendered.shape: raise ValueError('Target and predicted dimensions differ')
    if missing is None: valid=np.ones(target.shape[:2],bool)
    else: valid=missing==0
    # Report full frame and observed source-supported region separately.
    return dict(
        psnr=float(peak_signal_noise_ratio(target,rendered,data_range=255)),
        ssim=float(structural_similarity(target,rendered,channel_axis=2,data_range=255)),
        mae=float(np.mean(np.abs(target.astype(np.float32)-rendered.astype(np.float32)))),
        known_region_mae=float(np.mean(np.abs(target.astype(np.float32)-rendered.astype(np.float32))[valid])) if valid.any() else None,
    )


def load_scene(folder:Path,max_width=700):
    folder=Path(folder)
    image=load_image(folder/'im0.png')
    pfm=folder/'disp0.pfm'
    disparity=read_pfm(pfm) if pfm.exists() else np.load(folder/'disp0.npy')
    target=load_image(folder/'im1.png') if (folder/'im1.png').exists() else None
    image,disparity,target=scale_scene(image,disparity,max_width,target)
    disparity=repair_disparity(disparity)
    return image,disparity,target
