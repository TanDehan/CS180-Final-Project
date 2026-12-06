"""Experimental, conservative temporal completion for briefly occluded people.

No generative model or pose estimator. SAM supplies VISIBLE actor and opponent
masks. A real visible donor RGB frame supplies all repaired pixels. A validated
reference patch is tracked across a short occlusion run; unlike per-frame shape
closing, the silhouette does not randomly change donor on each output frame.

Limitations: heavily occluded / nonrigid poses remain difficult. If tracking or
appearance disagrees, return the untouched original rather than hallucinate.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np


def _mask(m):
    return np.uint8(m > 50) * 255


def _warp(array, M, shape, nearest=False):
    return cv2.warpAffine(array, M, (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)


def _actor_affine(src, dst, src_mask, dst_mask, *, full=False):
    """Estimate local actor motion, rejecting tracks on occluders/background."""
    if src.shape != dst.shape or src_mask.shape != dst_mask.shape:
        return None
    h, w = src_mask.shape
    g0 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    trusted = cv2.erode(_mask(src_mask), np.ones((5, 5), np.uint8))
    points = cv2.goodFeaturesToTrack(g0, maxCorners=260, qualityLevel=.006,
                                     minDistance=3, mask=trusted)
    if points is None or len(points) < 10:
        return None
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(g0, g1, points, None,
                                               winSize=(25,25), maxLevel=3)
    if forward is None or ok is None:
        return None
    backward, ok2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, forward, None,
                                                 winSize=(25,25), maxLevel=3)
    if backward is None or ok2 is None:
        return None
    p, q = points.reshape(-1,2), forward.reshape(-1,2)
    x = np.clip(np.rint(q[:,0]).astype(int), 0, w-1)
    y = np.clip(np.rint(q[:,1]).astype(int), 0, h-1)
    good = (ok.ravel()>0) & (ok2.ravel()>0)
    good &= np.linalg.norm(p - backward.reshape(-1,2), axis=1) < 1.5
    good &= dst_mask[y,x] > 50
    if good.sum() < 9:
        return None
    estimator = cv2.estimateAffine2D if full else cv2.estimateAffinePartial2D
    M, inliers = estimator(p[good],q[good],method=cv2.RANSAC,
                           ransacReprojThreshold=2,maxIters=1500)
    if M is None or inliers is None or int(inliers.sum()) < 8 or not np.isfinite(M).all():
        return None
    s = np.linalg.svd(M[:,:2],compute_uv=False)
    if min(s)<.80 or max(s)>1.22:
        return None
    # Translation beyond half the image is not a short-recovery alignment.
    if np.linalg.norm(M[:,2]) > .50 * np.hypot(h,w):
        return None
    return M


def _torso_zone(obs):
    h, w = obs.shape
    ys, xs = np.where(obs)
    if len(xs) < 100:
        return np.zeros((h,w), bool)
    x0,x1,y0,y1 = xs.min(),xs.max(),ys.min(),ys.max()
    bh = max(1, y1-y0+1)
    yy = np.arange(h)[:,None]
    # Shoulders to hips. Never reconstruct distant limbs in this prototype.
    zone = (yy >= y0 + .20*bh) & (yy < y0 + .72*bh)
    return np.broadcast_to(zone,(h,w))


def _bridge_shape(mask, other):
    """Make a small gap proposal; neither closing nor opponent alone is truth."""
    obs = mask > 50
    if np.count_nonzero(obs) < 100 or not np.any(other>50):
        return np.zeros_like(obs)
    ys,xs = np.where(obs)
    # Kernel adapts to body size, not input resolution or a hard-coded time.
    k = min(47, max(9, round(.22 * (xs.max()-xs.min()+1)) | 1))
    closing = cv2.morphologyEx(_mask(mask),cv2.MORPH_CLOSE,
                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0
    source_arm = cv2.dilate(_mask(other),
                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    # Close only at the occluding arm, never fill arbitrary mask concavities.
    return closing & ~obs & source_arm & _torso_zone(obs)


def _select_patches(proposal, budget, *, min_component=20):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(proposal),8)
    chunks=sorted(((int(stats[j,cv2.CC_STAT_AREA]),j) for j in range(1,n)),reverse=True)
    accepted=np.zeros_like(proposal)
    for area, label in chunks:
        if area<min_component:
            continue
        if int(accepted.sum())+area<=budget:
            accepted |= labels==label
    return accepted


def _anchor_from_donor(donor, target, donor_mask, target_mask, donor_other, target_other,
                       max_fraction=.12):
    obs=target_mask>50
    proposal=_bridge_shape(target_mask,target_other)
    if proposal.sum()<30:
        return None
    clean_donor = cv2.bitwise_and(_mask(donor_mask),cv2.bitwise_not(
        cv2.dilate(_mask(donor_other),np.ones((3,3),np.uint8))))
    M=_actor_affine(donor,target,clean_donor,target_mask,full=True)
    if M is None:
        return None
    transformed=_warp(clean_donor,M,obs.shape,nearest=True)>50
    rgb=_warp(donor,M,obs.shape)
    proposal &= transformed
    if proposal.sum()<25:
        return None
    budget=int(max_fraction*int(obs.sum()))
    if budget<25:
        return None
    accepted=_select_patches(proposal,budget)
    if accepted.sum()<25:
        return None
    # Independently validate donor texture against the VISIBLE jacket.
    overlap=obs & transformed & _torso_zone(obs)
    overlap=cv2.erode(np.uint8(overlap),np.ones((3,3),np.uint8))>0
    if overlap.sum()<100:
        return None
    err=np.mean(np.abs(rgb.astype(np.float32)-target.astype(np.float32)),axis=2)[overlap]
    if float(np.median(err))>9 or float(np.mean(err<20))<.67:
        return None
    return rgb,accepted


@dataclass
class Reference:
    frame_index:int
    actor_mask:np.ndarray
    rgb:np.ndarray
    patch:np.ndarray


class StabilizedCutout:
    """Create at most one anchored patch per local occlusion episode.

    Prepares references from REAL per-frame SAM masks, not flow proxy masks.
    Results are optional and always bounded by max_fraction of observed actor.
    """
    def __init__(self, frames, actor_masks, opponent_masks, fps, *, max_fraction=.12,
                 window_seconds=.12, donor_seconds=.4):
        if opponent_masks is None or len(frames)!=len(actor_masks) or len(frames)!=len(opponent_masks):
            raise ValueError('Frames and both sets of SAM masks must align')
        if not 0<max_fraction<=.12 or fps<=0:
            raise ValueError('Invalid repair budget or frame rate')
        self.frames=frames
        self.actors=actor_masks
        self.others=opponent_masks
        self.fps=float(fps)
        self.budget=float(max_fraction)
        self.window=max(1,int(round(window_seconds*fps)))
        self.donor_range=max(1,int(round(donor_seconds*fps)))
        self.refs=[]
        self._build()

    def _build(self):
        scores=[int(_bridge_shape(a,o).sum()) for a,o in zip(self.actors,self.others)]
        hot=[i for i,v in enumerate(scores) if v>=30]
        if not hot:return
        # One anchor per nearby group, not a different donor in every frame.
        runs=[]
        for i in hot:
            if not runs or i-runs[-1][-1]>self.window*2+1:
                runs.append([i])
            else:runs[-1].append(i)
        for run in runs:
            candidates=sorted(run,key=lambda i:scores[i],reverse=True)
            best=None
            for i in candidates[:4]:
                donors=sorted((j for j in range(max(0,i-self.donor_range),
                            min(len(self.frames),i+self.donor_range+1)) if j!=i),
                            key=lambda j:(abs(j-i), j))
                for j in donors:
                    if not np.any(self.actors[j]):continue
                    attempt=_anchor_from_donor(self.frames[j],self.frames[i],
                         self.actors[j],self.actors[i],self.others[j],self.others[i],
                         max_fraction=self.budget)
                    if attempt is None:continue
                    rgb,patch=attempt
                    if best is None or int(patch.sum())>int(best.patch.sum()):
                        best=Reference(i,self.actors[i],rgb,patch)
                    if int(patch.sum())>=int(.85*self.budget*np.count_nonzero(self.actors[i])):
                        break
                # Keep evaluating anchor frames: the strongest mask-only gap
                # can still have a weak usable RGB donor. Pick the best
                # validated patch, not the first one that happens to pass.
            if best is not None:self.refs.append(best)

    def repair(self,i):
        """Return (mask, RGB, repaired_px) compatible with the old renderer."""
        original=_mask(self.actors[i])
        restored=self.frames[i].astype(np.float32)
        empty=np.zeros_like(original)
        if not np.any(original) or not np.any(self.others[i]) or not self.refs:
            return original, restored,empty
        valid=[ref for ref in self.refs if abs(ref.frame_index-i)<=self.window]
        if not valid:return original,restored,empty
        ref=min(valid,key=lambda r:abs(r.frame_index-i))
        if ref.frame_index==i:
            patch=ref.patch & (original==0)
            rgb=ref.rgb
        else:
            M=_actor_affine(self.frames[ref.frame_index],self.frames[i],
                 ref.actor_mask,self.actors[i])
            if M is None:return original,restored,empty
            rgb=_warp(ref.rgb,M,original.shape)
            raw=_warp(np.uint8(ref.patch)*255,M,original.shape,nearest=True)>0
            support=_warp(_mask(ref.actor_mask),M,original.shape,nearest=True)>0
            zone=_torso_zone(original>0)
            # Never fill a nonoccluded part of the scene just because the
            # anchor had a missing arm in an earlier frame.
            arm=cv2.dilate(_mask(self.others[i]),
                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
            patch=raw & (original==0) & arm & zone
            nearby=cv2.dilate(original,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(49,49)))>0
            patch &= nearby
            # Compare robustly against observed actor RGB around the patch.
            region=cv2.dilate(np.uint8(raw)*255,
                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)))>0
            check=(original>0)&support&region
            if check.sum()<60:return original,restored,empty
            error=np.mean(np.abs(self.frames[i].astype(np.float32)-rgb.astype(np.float32)),axis=2)[check]
            if float(np.median(error))>9 or float(np.mean(error<20))<.67:
                return original,restored,empty
        budget=int(self.budget*cv2.countNonZero(original))
        if budget<5 or patch.sum()<5:return original,restored,empty
        if patch.sum()>budget:
            # Rank interior pixels first; never exceed the recovery allowance.
            d=cv2.distanceTransform(np.uint8(patch),cv2.DIST_L2,3)
            yy,xx=np.where(patch)
            order=np.argsort(-d[yy,xx],kind='stable')
            new=np.zeros_like(patch)
            chosen=order[:budget]
            new[yy[chosen],xx[chosen]]=True
            patch=new
        result=restored.copy()
        result[patch]=rgb[patch].astype(np.float32)
        matte=cv2.bitwise_or(original,np.uint8(patch)*255)
        return matte,result,np.uint8(patch)*255
